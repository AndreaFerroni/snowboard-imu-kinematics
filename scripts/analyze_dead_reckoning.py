"""
3D Dead Reckoning, Bird's-Eye Slalom Trajectories, Carving Slip Angle & Slope Estimation.

Generates docs/assets/fig08_dead_reckoning_birdseye_and_slip.png and prints
cohort statistics comparing World Cup Pro vs Amateur trajectories.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dead_reckoning import InertialDeadReckoner
from src.dynamics import BodyDynamics
from src.kinematics import JointKinematics
from src.loader import DataLoader
from src.segmentation import detect_turns


def main() -> None:
    loader = DataLoader(str(PROJECT_ROOT / "data"))
    records = []
    trajectories = {}

    for i in range(1, 7):
        aid = f"atleta_{i:02d}"
        ath = loader.load_athlete(aid)
        stat = ath["statica"]
        is_pro = ath.category == "agonista"

        for tname in sorted(ath.trials.keys()):
            if "discesa" not in tname:
                continue
            tr = ath[tname]
            turns = detect_turns(tr, stance=ath.stance)
            kin = JointKinematics(tr, stance=ath.stance, static_trial=stat).process()
            dyn = BodyDynamics(tr, stance=ath.stance).process(
                turns=turns, edging_roll_deg=kin.shank_edging_roll_deg
            )
            fs = tr.sensors[list(tr.sensors.keys())[0]].fs
            dr = InertialDeadReckoner(fs=fs).process(
                dyn, turns=turns, edging_roll_deg=kin.shank_edging_roll_deg
            )

            m = (dr.time >= turns[0].start_time) & (dr.time <= turns[-1].end_time)
            x_act = dr.x_piste_m[m] - dr.x_piste_m[m][0]
            y_act = dr.y_drop_m[m] - dr.y_drop_m[m][0]
            z_act = -dr.z_piste_m[m]

            records.append(
                {
                    "aid": aid,
                    "trial": tname,
                    "pro": is_pro,
                    "stance": ath.stance,
                    "v_base_kmh": dyn.v_base_kmh,
                    "slip_rms_deg": dr.slip_rms_deg,
                    "z_amp_m": float(np.max(np.abs(z_act))),
                    "x_dist_m": float(x_act[-1]),
                    "y_drop_m": float(-y_act[-1]),
                    "slope_est_deg": dr.estimated_slope_deg,
                }
            )
            if tname == "discesa_1":
                trajectories[aid] = (dr, kin, turns, m)

    print("=== DEAD RECKONING & SLOPE ESTIMATION (ALL 13 RUNS) ===")
    for r in records:
        grp = "PRO" if r["pro"] else "AMA"
        print(
            f"{r['aid']} ({grp}) {r['trial']:<10} | v={r['v_base_kmh']:4.1f} km/h | "
            f"Slip_RMS={r['slip_rms_deg']:4.1f}° | Z_max={r['z_amp_m']:4.2f}m | "
            f"Drop={r['y_drop_m']:5.1f}m over {r['x_dist_m']:5.1f}m | Est_Slope={r['slope_est_deg']:4.1f}°"
        )

    pro_slip = [r["slip_rms_deg"] for r in records if r["pro"]]
    ama_slip = [r["slip_rms_deg"] for r in records if not r["pro"]]
    _, p_slip = stats.mannwhitneyu(pro_slip, ama_slip)
    print(
        f"\nSlip Angle RMS: Pro = {np.mean(pro_slip):.1f}° ± {np.std(pro_slip):.1f}° "
        f"| Amateurs = {np.mean(ama_slip):.1f}° ± {np.std(ama_slip):.1f}° (p = {p_slip:.2e})"
    )

    # Generate 4-panel figure
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10), dpi=140)
    fig.patch.set_facecolor("#0d1117")
    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        ax.grid(True, color="#30363d", linestyle="--", alpha=0.5)

    # Panel A: Bird's-Eye View 2D Top-Down Slalom Trajectories (discesa_1)
    ax = axes[0, 0]
    colors = {
        "atleta_01": ("#388bfd", "-", "atleta_01 (Pro, Regular)"),
        "atleta_02": ("#58a6ff", "--", "atleta_02 (Pro, Goofy)"),
        "atleta_05": ("#f0883e", "-", "atleta_05 (Amateur, Goofy)"),
        "atleta_06": ("#f85149", "--", "atleta_06 (Amateur, Regular)"),
    }
    for aid, (col, ls, lbl) in colors.items():
        dr, _, _, m = trajectories[aid]
        x_act = dr.x_piste_m[m] - dr.x_piste_m[m][0]
        z_act = -dr.z_piste_m[m]
        ax.plot(x_act[:4500], z_act[:4500], color=col, linestyle=ls, lw=1.9, alpha=0.9, label=lbl)
    ax.set_xlabel("Downhill Piste Distance X [m]", fontsize=10)
    ax.set_ylabel("Lateral Trajectory Z [m]", fontsize=10)
    ax.set_title("A. Bird's-Eye View: 2D Dead Reckoning Slalom Trajectories", fontsize=11, fontweight="bold", color="#58a6ff")
    ax.legend(loc="upper right", fontsize=8.3)

    # Panel B: Board Heading psi_board vs Velocity Course psi_vel (atleta_01 vs atleta_05)
    ax = axes[0, 1]
    dr1, _, t1, m1 = trajectories["atleta_01"]
    dr5, _, t5, m5 = trajectories["atleta_05"]
    tt1 = dr1.time[m1] - dr1.time[m1][0]
    tt5 = dr5.time[m5] - dr5.time[m5][0]
    sl1 = tt1 <= 12.0
    sl5 = tt5 <= 12.0
    ax.plot(tt1[sl1], dr1.psi_board_deg[m1][sl1], color="#388bfd", lw=1.8, label="Pro Board Yaw ψ_board")
    ax.plot(tt1[sl1], dr1.psi_vel_deg[m1][sl1], color="#3fb950", ls="--", lw=1.6, label=f"Pro Velocity Course ψ_vel (Slip RMS {dr1.slip_rms_deg:.1f}°)")
    ax.plot(tt5[sl5], dr5.psi_board_deg[m5][sl5] - 90, color="#f0883e", lw=1.6, label="Amateur Board Yaw (-90° offset)")
    ax.plot(tt5[sl5], dr5.psi_vel_deg[m5][sl5] - 90, color="#f85149", ls="--", lw=1.4, label=f"Amateur Velocity Course (Slip RMS {dr5.slip_rms_deg:.1f}°)")
    ax.set_xlabel("Time [s]", fontsize=10)
    ax.set_ylabel("Heading / Course Angle [°]", fontsize=10)
    ax.set_title("B. Rail Carving (Pro) vs. Lateral Skidding (Amateur)", fontsize=11, fontweight="bold", color="#58a6ff")
    ax.legend(loc="upper right", fontsize=8)

    # Panel C: Slip Angle RMS Pro vs Amateurs
    ax = axes[1, 0]
    bp = ax.boxplot(
        [pro_slip, ama_slip],
        positions=[1, 2],
        widths=0.45,
        patch_artist=True,
        medianprops=dict(color="#f0f6fc", linewidth=2),
    )
    bp["boxes"][0].set_facecolor("#1f6feb")
    bp["boxes"][1].set_facecolor("#d29922")
    ax.scatter(np.ones(len(pro_slip)) + np.random.default_rng(1).uniform(-0.08, 0.08, len(pro_slip)), pro_slip, c="#79c0ff", s=45, zorder=5)
    ax.scatter(np.full(len(ama_slip), 2) + np.random.default_rng(2).uniform(-0.08, 0.08, len(ama_slip)), ama_slip, c="#ffa657", s=45, zorder=5)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"World Cup Pro\n({np.mean(pro_slip):.1f}°)", f"Amateurs\n({np.mean(ama_slip):.1f}°)"], fontsize=9.5)
    ax.set_ylabel("RMS Slip Angle β_slip [°]", fontsize=10)
    ax.set_title(f"C. Carving Slip Angle β_slip (p = {p_slip:.1e})", fontsize=11, fontweight="bold", color="#58a6ff")

    # Panel D: Estimated Slope Angle from specific force at Ek
    ax = axes[1, 1]
    aids = [f"atleta_{i:02d}" for i in range(1, 7)]
    ath_slopes = [np.mean([r["slope_est_deg"] for r in records if r["aid"] == a]) for a in aids]
    bar_cols = ["#388bfd" if i < 3 else "#f0883e" for i in range(6)]
    bars = ax.bar(aids, ath_slopes, color=bar_cols, alpha=0.85, width=0.55)
    ax.axhline(18.0, color="#3fb950", ls="--", lw=1.8, label="Val Senales Nominal Slope (~18°)")
    for b, val in zip(bars, ath_slopes, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}°", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("IMU-Estimated Slope @ Ek [°]", fontsize=10)
    ax.set_title("D. Piste Slope Estimation from Specific Force at Edge Switches", fontsize=11, fontweight="bold", color="#58a6ff")
    ax.set_ylim(0, 42)
    ax.legend(loc="upper right", fontsize=8.5)

    plt.suptitle("3D Dead Reckoning, Bird's-Eye View, Slip Angle & Slope Estimation", fontsize=13, fontweight="bold", color="#f0f6fc", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_repo = PROJECT_ROOT / "docs" / "assets" / "fig08_dead_reckoning_birdseye_and_slip.png"
    out_repo.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_repo, dpi=140)
    plt.close(fig)
    print(f"\nSaved figure to: {out_repo}")


if __name__ == "__main__":
    main()
