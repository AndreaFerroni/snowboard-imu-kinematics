"""Generates Figure 07: PCA Board-Edge Turn Segmentation vs. Raw Tibial Gyroscope (atleta_02)."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.filter import butterworth_lowpass  # noqa: E402
from src.kinematics import align_sensor_to_anatomical, compute_gravity_tilt  # noqa: E402
from src.loader import DataLoader  # noqa: E402
from src.segmentation import detect_turns  # noqa: E402


def main() -> None:
    loader = DataLoader(str(PROJECT_ROOT / "data"))
    ath2 = loader.load_athlete("atleta_02")
    tr2 = ath2["discesa_2"]
    sens = tr2.sensors["shank_r"]
    fs = sens.fs

    # Legacy raw gyr_y signal & peaks
    gyr_y_filt = butterworth_lowpass(sens.gyr[:, 1], cutoff_hz=1.0, fs=fs)
    pos_old, _ = find_peaks(gyr_y_filt, distance=int(0.85 * fs), prominence=0.6, height=0.5)
    neg_old, _ = find_peaks(-gyr_y_filt, distance=int(0.85 * fs), prominence=0.6, height=0.5)
    ev_old = sorted(
        [(int(i), 1, abs(gyr_y_filt[i])) for i in pos_old]
        + [(int(i), -1, abs(gyr_y_filt[i])) for i in neg_old]
    )
    alt_old = []
    for e in ev_old:
        if not alt_old:
            alt_old.append(e)
        elif alt_old[-1][1] == e[1]:
            if e[2] > alt_old[-1][2]:
                alt_old[-1] = e
        else:
            alt_old.append(e)
    s_idx = next(idx for idx, e in enumerate(alt_old) if e[1] == -1)
    edges_old = [e[0] for e in alt_old[s_idx : s_idx + 13]]
    durs_old = np.diff(sens.time[edges_old])

    # PCA board-edge segmentation from detect_turns
    turns_new = detect_turns(tr2, stance="goofy")
    durs_new = [t.duration for t in turns_new]
    edges_new = [turns_new[0].start_sample] + [t.end_sample for t in turns_new]
    gates_new = [t.gate_sample for t in turns_new]

    q_anat = align_sensor_to_anatomical(sens.quat, "shank_r")
    _, roll_deg = compute_gravity_tilt(q_anat, q_static_mean=q_anat[0], is_anatomical=True)
    roll_lp = butterworth_lowpass(roll_deg - np.median(roll_deg), cutoff_hz=1.0, fs=fs)
    droll = np.gradient(np.deg2rad(roll_lp), 1.0 / fs)
    if np.corrcoef(droll, gyr_y_filt)[0, 1] < 0:
        droll = -droll

    # Compute cohort phase durations dynamically for Panel D
    phase_sums = {("Pro", "backside"): [], ("Pro", "frontside"): [], ("Amateur", "backside"): [], ("Amateur", "frontside"): []}
    for i in range(1, 7):
        aid = f"atleta_{i:02d}"
        ath = loader.load_athlete(aid)
        grp = "Pro" if ath.category == "agonista" else "Amateur"
        for tname in sorted(ath.trials.keys()):
            if "discesa" not in tname:
                continue
            for t in detect_turns(ath[tname], stance=ath.stance):
                phase_sums[(grp, t.turn_type)].append((t.t1_entry, t.t2_exit))

    def _mean_pair(key):
        arr = np.array(phase_sums[key])
        return float(arr[:, 0].mean()), float(arr[:, 1].mean())

    pro_b1, pro_b2 = _mean_pair(("Pro", "backside"))
    pro_f1, pro_f2 = _mean_pair(("Pro", "frontside"))
    ama_b1, ama_b2 = _mean_pair(("Amateur", "backside"))
    ama_f1, ama_f2 = _mean_pair(("Amateur", "frontside"))

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=140)
    fig.patch.set_facecolor("#0d1117")
    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        ax.grid(True, color="#30363d", linestyle="--", alpha=0.5)

    # Panel A: Signal comparison on atleta_02 discesa_2
    t0, t1 = sens.time[edges_new[0]] - 0.5, sens.time[edges_new[6]] + 0.5
    m = (sens.time >= t0) & (sens.time <= t1)
    ax = axes[0, 0]
    ax.plot(
        sens.time[m],
        gyr_y_filt[m],
        color="#f0883e",
        lw=1.6,
        alpha=0.85,
        label="Legacy: raw gyr_y (rotated by ~57° binding)",
    )
    ax.plot(
        sens.time[m],
        droll[m],
        color="#3fb950",
        lw=2.0,
        label="PCA-Aligned: d(roll_PCA)/dt (board-edge aligned)",
    )
    for e in edges_old:
        if t0 <= sens.time[e] <= t1:
            ax.axvline(sens.time[e], color="#f0883e", ls=":", lw=1.2, alpha=0.7)
    for e in edges_new:
        if t0 <= sens.time[e] <= t1:
            ax.axvline(sens.time[e], color="#3fb950", ls="--", lw=1.4, alpha=0.85)
    ax.set_title(
        "A. Edge Switches on atleta_02 (Goofy): Raw gyr_y vs. PCA Roll Rate",
        fontsize=11,
        fontweight="bold",
        color="#58a6ff",
    )
    ax.set_xlabel("Time [s]", fontsize=9.5)
    ax.set_ylabel("Angular Velocity [rad/s]", fontsize=9.5)
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel B: Turn durations on atleta_02 discesa_2 (Old vs New)
    ax = axes[0, 1]
    x = np.arange(1, len(durs_new) + 1)
    ax.plot(
        np.arange(1, len(durs_old) + 1),
        durs_old,
        "o--",
        color="#f0883e",
        lw=1.8,
        ms=6,
        label=f"Legacy (gyr_y): σ = {np.std(durs_old):.2f} s (zig-zag asymmetry)",
    )
    ax.plot(
        x,
        durs_new,
        "s-",
        color="#3fb950",
        lw=2.2,
        ms=6,
        label=f"PCA-Aligned: σ = {np.std(durs_new):.2f} s (symmetric)",
    )
    ax.set_xticks(x)
    ax.set_xlabel("Turn Index (1..12)", fontsize=9.5)
    ax.set_ylabel("Turn Duration [s]", fontsize=9.5)
    ax.set_title(
        "B. Eliminating Goofy Stance Asymmetry (atleta_02, discesa_2)",
        fontsize=11,
        fontweight="bold",
        color="#58a6ff",
    )
    ax.set_ylim(0.4, 3.2)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel C: Edging roll + detected gates inside interior window
    ax = axes[1, 0]
    ax.plot(sens.time[m], roll_lp[m], color="#388bfd", lw=2.0, label="PCA Edging Roll Angle (°)")
    for e in edges_new:
        if t0 <= sens.time[e] <= t1:
            ax.plot(sens.time[e], roll_lp[e], "o", color="#00d2ff", ms=7, zorder=5)
    for g in gates_new:
        if t0 <= sens.time[g] <= t1:
            ax.plot(sens.time[g], roll_lp[g], "^", color="#f85149", ms=9, zorder=6)
    ax.plot([], [], "o", color="#00d2ff", ms=7, label="Edge Switch Ek (roll ≈ 0°)")
    ax.plot([], [], "^", color="#f85149", ms=9, label="Gate Passage Gk (turn apex)")
    ax.axhline(0, color="#8b949e", ls=":", lw=1)
    ax.set_ylim(-92, 114)
    ax.set_title(
        "C. Coupled Ek (0°) & Gk (Apex) Detection in Interior Bounds",
        fontsize=11,
        fontweight="bold",
        color="#58a6ff",
    )
    ax.set_xlabel("Time [s]", fontsize=9.5)
    ax.set_ylabel("Edging Roll [°]", fontsize=9.5)
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel D: T1B, T2B, T1F, T2F Thesis vs PCA Algorithm
    ax = axes[1, 1]
    phases = ["T1B\n(Back In)", "T2B\n(Back Out)", "T1F\n(Front In)", "T2F\n(Front Out)"]
    thesis_ea = [0.89, 0.97, 0.65, 0.97]
    new_ea = [pro_b1, pro_b2, pro_f1, pro_f2]
    thesis_ra = [0.99, 1.53, 1.23, 1.31]
    new_ra = [ama_b1, ama_b2, ama_f1, ama_f2]
    xp = np.arange(4)
    w = 0.2
    ax.bar(xp - 1.5 * w, thesis_ea, w, color="#1f6feb", alpha=0.55, hatch="//", edgecolor="white", label="Thesis Pro (8 ath.)")
    ax.bar(xp - 0.5 * w, new_ea, w, color="#388bfd", alpha=0.95, label="PCA Pro (6 OPAL)")
    ax.bar(xp + 0.5 * w, thesis_ra, w, color="#d29922", alpha=0.55, hatch="//", edgecolor="white", label="Thesis Amateur (8 ath.)")
    ax.bar(xp + 1.5 * w, new_ra, w, color="#f0883e", alpha=0.95, label="PCA Amateur (6 OPAL)")
    ax.set_xticks(xp)
    ax.set_xticklabels(phases, fontsize=9)
    ax.set_ylabel("Mean Phase Duration [s]", fontsize=9.5)
    ax.set_title(
        "D. Turn Phase Durations (T1/T2): ECSS 2019 Benchmark vs. PCA",
        fontsize=11,
        fontweight="bold",
        color="#58a6ff",
    )
    ax.set_ylim(0, 1.85)
    ax.legend(loc="upper left", fontsize=8, ncol=2)

    plt.suptitle(
        "PCA Board-Edge Turn Segmentation vs. Legacy Raw Tibial Gyroscope",
        fontsize=13,
        fontweight="bold",
        color="#f0f6fc",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_repo = PROJECT_ROOT / "docs" / "assets" / "fig07_segmentation_comparison_atleta02.png"
    out_repo.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_repo, dpi=140)
    plt.close(fig)
    print(f"Saved figure to: {out_repo}")


if __name__ == "__main__":
    main()
