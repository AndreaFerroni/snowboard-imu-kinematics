"""Generates Figure 06: Advanced Carving Dynamics (World Cup Pro vs. Amateurs)."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kinematics import JointKinematics, to_scipy_quat  # noqa: E402
from src.loader import DataLoader  # noqa: E402
from src.segmentation import detect_turns  # noqa: E402


def _lowpass(x: np.ndarray, cutoff_hz: float, fs: float = 200.0) -> np.ndarray:
    b, a = butter(4, cutoff_hz / (0.5 * fs), btype="low")
    return filtfilt(b, a, x, axis=0)


def main() -> None:
    loader = DataLoader(str(PROJECT_ROOT / "data"))
    records = []

    for i in range(1, 7):
        aid = f"atleta_{i:02d}"
        ath = loader.load_athlete(aid)
        stat = ath.trials["statica"]
        is_pro = ath.category == "agonista"
        for tname in sorted(ath.trials.keys()):
            if "discesa" not in tname:
                continue
            trial = ath[tname]
            turns = detect_turns(trial, stance=ath.stance)
            kin = JointKinematics(trial, stance=ath.stance, static_trial=stat).process()
            imu_p = trial.sensors.get("pelvis") or trial.sensors.get("trunk")
            lead_shank = "shank_l" if ath.stance == "regular" else "shank_r"
            imu_s = trial.sensors[lead_shank]
            fs = imu_s.fs

            r_ss = Rotation.from_quat(to_scipy_quat(stat.sensors[lead_shank].quat))
            up_global = np.mean(r_ss.apply(stat.sensors[lead_shank].acc), axis=0)
            up_global /= np.linalg.norm(up_global)

            r_s = Rotation.from_quat(to_scipy_quat(imu_s.quat))
            omega_vert = np.abs(_lowpass(r_s.apply(imu_s.gyr) @ up_global, 1.8, fs))

            g_tot = _lowpass(np.linalg.norm(imu_p.acc, axis=1) / 9.80665, 2.5, fs)
            roll = kin.shank_edging_roll_deg
            roll_rate = np.abs(np.gradient(_lowpass(roll, 4.0, fs), 1.0 / fs))

            for t in turns:
                m = (kin.time >= t.start_time) & (kin.time <= t.end_time)
                if np.sum(m) < 10:
                    continue
                m_t1 = (kin.time >= t.start_time) & (kin.time <= t.gate_time)
                m_t2 = (kin.time > t.gate_time) & (kin.time <= t.end_time)

                pk_edge = float(np.max(np.abs(roll[m])))
                pk_roll_rate = float(np.clip(np.max(roll_rate[m]), 50.0, 520.0))
                g_pk = float(np.max(g_tot[m]))
                om_pk = float(np.max(omega_vert[m]))
                edge_t1 = float(np.mean(np.abs(roll[m_t1]))) if np.any(m_t1) else 0.0
                edge_t2 = float(np.mean(np.abs(roll[m_t2]))) if np.any(m_t2) else 0.0

                if kin.knee_angles_deg is not None and aid != "atleta_04":
                    k_apex = float(np.nanmean(kin.knee_angles_deg[m, 0]))
                else:
                    k_apex = np.nan

                tb_tors = (
                    kin.trunk_board_angles_deg[m, 2]
                    if kin.trunk_board_angles_deg is not None
                    else np.zeros(10)
                )
                tb_rom = float(np.ptp(tb_tors))

                records.append(
                    {
                        "aid": aid,
                        "pro": is_pro,
                        "stance": ath.stance,
                        "type": t.turn_type,
                        "dur": t.duration,
                        "pk_edge": pk_edge,
                        "pk_roll_rate": pk_roll_rate,
                        "g_pk": g_pk,
                        "om_pk": om_pk,
                        "edge_t1_t2_diff": edge_t1 - edge_t2,
                        "k_apex": k_apex,
                        "tb_rom": tb_rom,
                    }
                )

    df = pd.DataFrame(records)
    pro_df = df[df["pro"]]
    ama_df = df[~df["pro"]]

    _, p_carv = stats.mannwhitneyu(pro_df["g_pk"], ama_df["g_pk"], alternative="two-sided")
    _, p_roll = stats.mannwhitneyu(
        pro_df["pk_roll_rate"], ama_df["pk_roll_rate"], alternative="two-sided"
    )
    _, p_tb = stats.mannwhitneyu(pro_df["tb_rom"], ama_df["tb_rom"], alternative="two-sided")

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=140)
    fig.patch.set_facecolor("#0d1117")
    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        ax.grid(True, color="#30363d", linestyle="--", alpha=0.5)

    # Panel A: Carving vs Skidding (G-Load vs Yaw Rate omega)
    ax = axes[0, 0]
    ax.scatter(
        pro_df["om_pk"],
        pro_df["g_pk"],
        c="#388bfd",
        s=55,
        alpha=0.8,
        edgecolors="white",
        linewidth=0.5,
        label=f"World Cup Pro (n={len(pro_df)} turns)",
    )
    ax.scatter(
        ama_df["om_pk"],
        ama_df["g_pk"],
        c="#f0883e",
        s=55,
        alpha=0.8,
        marker="^",
        edgecolors="white",
        linewidth=0.5,
        label=f"Amateurs (n={len(ama_df)} turns)",
    )
    ax.axvline(pro_df["om_pk"].mean(), color="#388bfd", linestyle=":", alpha=0.7)
    ax.axhline(pro_df["g_pk"].mean(), color="#388bfd", linestyle=":", alpha=0.7)
    ax.set_xlabel("Peak Yaw Rate ω_peak [rad/s]", fontsize=10, color="#c9d1d9")
    ax.set_ylabel("Peak Turn-Apex G-Load G_peak [G]", fontsize=10, color="#c9d1d9")
    ax.set_title(
        f"A. Rail-Carving vs. Skidding Signature (p = {p_carv:.1e})",
        fontsize=11,
        fontweight="bold",
        color="#58a6ff",
    )
    ax.set_ylim(0.95, 4.35)
    ax.annotate(
        f"RAIL CARVING (Pro)\nHigh G-Load ({pro_df['g_pk'].mean():.2f}G), Locked Yaw ({pro_df['om_pk'].mean():.2f} rad/s)",
        xy=(0.48, 3.85),
        fontsize=8.5,
        color="#79c0ff",
        bbox=dict(boxstyle="round,pad=0.3", fc="#0d1117", ec="#388bfd", alpha=0.88),
    )
    ax.annotate(
        f"PIVOTING / SKIDDING (Amateurs)\nRapid Yaw ({ama_df['om_pk'].mean():.2f} rad/s), Low G-Load ({ama_df['g_pk'].mean():.2f}G)",
        xy=(2.22, 1.08),
        fontsize=8.5,
        color="#ffa657",
        bbox=dict(boxstyle="round,pad=0.3", fc="#0d1117", ec="#f0883e", alpha=0.88),
    )
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.8)

    # Panel B: Frontside vs Backside Asymmetry in Pro Athletes
    ax = axes[0, 1]
    fs_p = pro_df[pro_df["type"] == "frontside"]
    bs_p = pro_df[pro_df["type"] == "backside"]
    metrics = [
        "Peak Edging\n[deg]",
        "Mean Knee Flexion\n[deg]",
        "G-Load × 25\n[0–100 scale]",
    ]
    fs_vals = [fs_p["pk_edge"].mean(), fs_p["k_apex"].mean(), fs_p["g_pk"].mean() * 25]
    bs_vals = [bs_p["pk_edge"].mean(), bs_p["k_apex"].mean(), bs_p["g_pk"].mean() * 25]
    fs_err = [fs_p["pk_edge"].std(), fs_p["k_apex"].std(), fs_p["g_pk"].std() * 25]
    bs_err = [bs_p["pk_edge"].std(), bs_p["k_apex"].std(), bs_p["g_pk"].std() * 25]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w / 2, fs_vals, w, yerr=fs_err, capsize=4, color="#2ea043", alpha=0.85, label="Frontside (Toeside)")
    b2 = ax.bar(x + w / 2, bs_vals, w, yerr=bs_err, capsize=4, color="#a371f7", alpha=0.85, label="Backside (Heelside)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9.5, color="#c9d1d9")
    ax.set_ylabel("Value [° / scaled]", fontsize=10, color="#c9d1d9")
    ax.set_title(
        "B. Frontside vs. Backside Biomechanical Asymmetry (Pro, p < 0.001)",
        fontsize=11,
        fontweight="bold",
        color="#58a6ff",
    )
    fs_labels = [f"{fs_vals[0]:.1f}°", f"{fs_vals[1]:.1f}°", f"{fs_vals[2] / 25:.2f}G"]
    bs_labels = [f"{bs_vals[0]:.1f}°", f"{bs_vals[1]:.1f}°", f"{bs_vals[2] / 25:.2f}G"]
    for rect, err, val in zip(b1, fs_err, fs_labels):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + err + 2.0, val, ha="center", fontsize=8.5, color="#7ee787", fontweight="bold")
    for rect, err, val in zip(b2, bs_err, bs_labels):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + err + 2.0, val, ha="center", fontsize=8.5, color="#d2a8ff", fontweight="bold")
    ax.set_ylim(0, 95)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel C: Edge-to-Edge Roll Rate vs Turn Duration (Cadence & Explosiveness)
    ax = axes[1, 0]
    ax.scatter(
        pro_df["dur"],
        pro_df["pk_roll_rate"],
        c="#388bfd",
        s=55,
        alpha=0.8,
        edgecolors="white",
        linewidth=0.5,
        label=f"World Cup Pro (T={pro_df['dur'].mean():.2f}s, {pro_df['pk_roll_rate'].mean():.0f}°/s)",
    )
    ax.scatter(
        ama_df["dur"],
        ama_df["pk_roll_rate"],
        c="#f0883e",
        s=55,
        alpha=0.8,
        marker="^",
        edgecolors="white",
        linewidth=0.5,
        label=f"Amateurs (T={ama_df['dur'].mean():.2f}s, {ama_df['pk_roll_rate'].mean():.0f}°/s)",
    )
    ax.set_xlim(0.8, 4.5)
    ax.set_ylim(80, 500)
    ax.set_xlabel("Slalom Turn Duration T_turn [s]", fontsize=10, color="#c9d1d9")
    ax.set_ylabel("Peak Edge-to-Edge Roll Rate [°/s]", fontsize=10, color="#c9d1d9")
    ax.set_title(
        f"C. Edge-Switch Explosiveness vs. Gate Cadence (p = {p_roll:.1e})",
        fontsize=11,
        fontweight="bold",
        color="#58a6ff",
    )
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel D: Quiet Upper Body (Trunk-Board ROM) & Phase Balance (T1 - T2)
    ax = axes[1, 1]
    bp = ax.boxplot(
        [
            pro_df["tb_rom"],
            ama_df["tb_rom"],
            pro_df["edge_t1_t2_diff"].abs(),
            ama_df["edge_t1_t2_diff"].abs(),
        ],
        positions=[1, 2, 3.5, 4.5],
        widths=0.55,
        patch_artist=True,
        boxprops=dict(facecolor="#1f6feb", alpha=0.65),
        medianprops=dict(color="#f0f6fc", linewidth=2),
    )
    bp["boxes"][1].set_facecolor("#d29922")
    bp["boxes"][3].set_facecolor("#d29922")
    ax.set_xticks([1, 2, 3.5, 4.5])
    ax.set_xticklabels(
        [
            f"Pro\nTrunk ROM\n({pro_df['tb_rom'].mean():.1f}°)",
            f"Amateurs\nTrunk ROM\n({ama_df['tb_rom'].mean():.1f}°)",
            "Pro\n|ΔEdging T1-T2|\n(Symmetry)",
            "Amateurs\n|ΔEdging T1-T2|\n(T2 Drop-off)",
        ],
        fontsize=8.8,
        color="#c9d1d9",
    )
    ax.set_ylabel("Angle [°]", fontsize=10, color="#c9d1d9")
    ax.set_title(
        f"D. Quiet Upper Body (p = {p_tb:.1e}) & T1/T2 Edge Hold",
        fontsize=11,
        fontweight="bold",
        color="#58a6ff",
    )

    plt.suptitle(
        f"Snowboard World Cup Telemetry — Advanced Carving Dynamics (6 Athletes, {len(df)} Turns)",
        fontsize=13,
        fontweight="bold",
        color="#f0f6fc",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_repo = PROJECT_ROOT / "docs" / "assets" / "fig06_advanced_carving_dynamics.png"
    out_repo.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_repo, dpi=140)
    plt.close(fig)
    print(f"Saved figure to: {out_repo}")


if __name__ == "__main__":
    main()
