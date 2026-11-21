"""
Cohort analysis: 3D joint kinematics and shank edging across OPAL athletes.

Computes per-turn joint kinematics (knee, hip, trunk Cardan ZXY angles and
gravity-referenced leading shank edging/tilt, boresighted to each athlete's
upright 'statica' trial), runs Pro vs. Amateur statistical comparisons, and
exports the summary figure to docs/assets/fig05_knee_kinematics_and_edging.png.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kinematics import JointKinematics
from src.loader import DataLoader
from src.segmentation import detect_turns


def collect_turn_kinematics(data_root: Path) -> pd.DataFrame:
    """Collects per-turn 3D kinematic metrics across all included OPAL trials."""
    loader = DataLoader(str(data_root))
    df_idx = loader.trials_index
    opal_df = df_idx[
        (df_idx["system"] == "OPAL") & (df_idx["included_in_thesis_anova"] == True)
    ]

    records = []
    for athlete_id in sorted(opal_df["athlete_id"].unique()):
        athlete = loader.load_athlete(athlete_id)
        static_trial = athlete.trials.get("statica")
        ath_rows = opal_df[opal_df["athlete_id"] == athlete_id]

        for _, row in ath_rows.iterrows():
            trial_name = row["trial_type"]
            trial = athlete.trials[trial_name]
            turns = [t for t in detect_turns(trial, stance=athlete.stance) if t.duration < 4.0]
            kin = JointKinematics(trial, stance=athlete.stance, static_trial=static_trial).process()
            knee_valid = kin.knee_angles_deg is not None

            for turn in turns:
                s, g, e = turn.start_sample, turn.gate_sample, turn.end_sample

                records.append(
                    {
                        "athlete_id": athlete_id,
                        "category": "Pro" if athlete.category == "agonista" else "Amateur",
                        "stance": athlete.stance,
                        "trial_name": trial_name,
                        "turn_index": turn.turn_index,
                        "turn_type": turn.turn_type,
                        "duration_s": turn.duration,
                        "edging_peak_deg": float(np.max(np.abs(kin.shank_edging_roll_deg[s:e]))),
                        "tilt_peak_deg": float(np.max(kin.shank_tilt_deg[s:e])),
                        "knee_rom_deg": (
                            float(np.ptp(kin.knee_angles_deg[s:e, 0])) if knee_valid else np.nan
                        ),
                        "knee_rom_t1_deg": (
                            float(np.ptp(kin.knee_angles_deg[s:g, 0])) if knee_valid and g > s else np.nan
                        ),
                        "knee_rom_t2_deg": (
                            float(np.ptp(kin.knee_angles_deg[g:e, 0])) if knee_valid and e > g else np.nan
                        ),
                        "trunk_flex_rom_deg": float(np.ptp(kin.trunk_angles_deg[s:e, 0])),
                        "trunk_torsion_rom_deg": float(np.ptp(kin.trunk_angles_deg[s:e, 2])),
                    }
                )

    return pd.DataFrame(records)


def print_stats_summary(df: pd.DataFrame) -> None:
    """Prints Pro vs. Amateur summary statistics (Welch t-test and Mann-Whitney U)."""
    metrics = [
        ("edging_peak_deg", "Peak Shank Edging (deg)"),
        ("tilt_peak_deg", "Peak Shank Tilt (deg)"),
        ("knee_rom_deg", "Knee Flexion ROM (deg)"),
        ("trunk_flex_rom_deg", "Trunk Flexion ROM (deg)"),
        ("trunk_torsion_rom_deg", "Trunk Axial Torsion ROM (deg)"),
    ]
    print(f"\nCohort Turn Kinematics Summary (N={len(df)} clean turns across 6 OPAL athletes)")
    print("-" * 92)
    print(f"{'Metric':<30} | {'Pro (mean±sd)':<18} | {'Amateur (mean±sd)':<18} | {'Welch p':<10} | {'MW-U p':<10}")
    print("-" * 92)
    for col, label in metrics:
        pro = df.loc[df["category"] == "Pro", col].dropna()
        ama = df.loc[df["category"] == "Amateur", col].dropna()
        _, p_t = stats.ttest_ind(pro, ama, equal_var=False)
        _, p_u = stats.mannwhitneyu(pro, ama, alternative="two-sided")
        print(
            f"{label:<30} | {pro.mean():6.2f} ± {pro.std():5.2f} (n={len(pro):2d}) | "
            f"{ama.mean():6.2f} ± {ama.std():5.2f} (n={len(ama):2d}) | {p_t:9.2e} | {p_u:9.2e}"
        )


def generate_summary_figure(data_root: Path, df: pd.DataFrame, out_path: Path) -> None:
    """Generates the 3-panel 3D kinematics & edging summary figure."""
    loader = DataLoader(str(data_root))
    ath1 = loader.load_athlete("atleta_01")
    trial1 = ath1.trials["discesa_1"]
    static1 = ath1.trials["statica"]
    turns1 = [t for t in detect_turns(trial1, stance=ath1.stance) if t.duration < 4.0]
    kin1 = JointKinematics(trial1, stance=ath1.stance, static_trial=static1).process()

    # Select a clean ~12s window covering consecutive turns
    win_turns = turns1[2:8]
    t_start = win_turns[0].start_time - 0.3
    t_end = win_turns[-1].end_time + 0.3
    mask = (kin1.time >= t_start) & (kin1.time <= t_end)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(12, 8), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.28)

    # Panel A: Single-trial walkthrough
    ax_a = fig.add_subplot(gs[0, :])
    t_vec = kin1.time[mask]
    ax_a.plot(
        t_vec,
        kin1.shank_edging_roll_deg[mask],
        color="#1f77b4",
        lw=1.8,
        label="Leading Shank Edging Roll (°)",
    )
    ax_a.plot(
        t_vec,
        kin1.knee_angles_deg[mask, 0],
        color="#d62728",
        lw=1.6,
        label="Leading Knee Flexion (°)",
    )
    ax_a.axhline(0.0, color="#888888", lw=0.8, ls=":")

    for idx, turn in enumerate(win_turns):
        ax_a.axvspan(turn.start_time, turn.gate_time, color="#eef5fc", alpha=0.7)
        ax_a.axvspan(turn.gate_time, turn.end_time, color="#fdf2ed", alpha=0.7)
        ax_a.axvline(turn.start_time, color="#555555", lw=0.9, ls="--")
        ax_a.axvline(turn.gate_time, color="#2ca02c", lw=1.0, ls=":")
        if idx == len(win_turns) - 1:
            ax_a.axvline(turn.end_time, color="#555555", lw=0.9, ls="--")
        ax_a.text(
            turn.gate_time,
            74,
            f"G{turn.turn_index}",
            ha="center",
            va="top",
            fontsize=8,
            color="#2ca02c",
            fontweight="bold",
        )

    ax_a.set_xlim(t_start, t_end)
    ax_a.set_ylim(-75, 82)
    ax_a.set_xlabel("Time (s)")
    ax_a.set_ylabel("Angle (°)")
    ax_a.set_title(
        "A. World Cup Athlete (atleta_01, discesa_1) — Static-Calibrated Shank Edging & Knee Flexion Across Turns",
        loc="left",
        fontweight="bold",
    )
    ax_a.legend(loc="lower right", frameon=True, ncol=2, fontsize=9)

    # Panel B: Edging & Tilt Pro vs Amateur
    ax_b = fig.add_subplot(gs[1, 0])
    _plot_grouped_box(
        ax_b,
        df,
        metrics=[("edging_peak_deg", "Peak Edging"), ("tilt_peak_deg", "Peak Tilt")],
        ylabel="Peak Angle (°)",
        title="B. Board Edging & Shank Tilt (Pro vs. Amateur)",
        y_cap=103.0,
    )
    ax_b.set_ylim(12, 130)

    # Panel C: Knee ROM & Trunk Torsion ROM
    ax_c = fig.add_subplot(gs[1, 1])
    _plot_grouped_box(
        ax_c,
        df,
        metrics=[("knee_rom_deg", "Knee Flex ROM*"), ("trunk_torsion_rom_deg", "Trunk Torsion ROM")],
        ylabel="Range of Motion (°)",
        title="C. Joint ROM (Pro vs. Amateur)",
    )
    ax_c.set_ylim(0, 195)
    ax_c.text(
        0.02,
        -0.18,
        "*atleta_04 right-thigh sensor defect excluded from Knee ROM.",
        transform=ax_c.transAxes,
        fontsize=8,
        color="#555555",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"Saved figure to {out_path}")


def _plot_grouped_box(ax, df: pd.DataFrame, metrics, ylabel: str, title: str, y_cap: float | None = None) -> None:
    positions = []
    data = []
    colors = []
    tick_pos = []
    tick_labels = []

    palette = {"Pro": "#1f77b4", "Amateur": "#ff7f0e"}
    rng = np.random.default_rng(42)

    for i, (col, label) in enumerate(metrics):
        base = i * 3.0
        for j, cat in enumerate(["Pro", "Amateur"]):
            vals = df.loc[df["category"] == cat, col].dropna().values
            pos = base + j * 0.9
            positions.append(pos)
            data.append(vals)
            colors.append(palette[cat])
            jitter = rng.normal(0, 0.08, size=len(vals))
            ax.scatter(np.full_like(vals, pos) + jitter, vals, color=palette[cat], alpha=0.35, s=14, zorder=3)

        pro_vals = df.loc[df["category"] == "Pro", col].dropna()
        ama_vals = df.loc[df["category"] == "Amateur", col].dropna()
        _, p_val = stats.mannwhitneyu(pro_vals, ama_vals, alternative="two-sided")
        p_txt = f"p={p_val:.1e}" if p_val < 0.001 else f"p={p_val:.3f}"
        y_top = max(np.percentile(pro_vals, 98), np.percentile(ama_vals, 98)) * 1.07
        if y_cap is not None:
            y_top = min(y_top, y_cap)
        ax.text(base + 0.45, y_top, p_txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        tick_pos.append(base + 0.45)
        tick_labels.append(label)

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.6,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.6},
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
        patch.set_edgecolor(c)

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    handles = [
        plt.Line2D([0], [0], color=palette["Pro"], lw=6, alpha=0.5, label="World Cup Pro"),
        plt.Line2D([0], [0], color=palette["Amateur"], lw=6, alpha=0.5, label="Amateur"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=8.5)


if __name__ == "__main__":
    data_dir = PROJECT_ROOT / "data"
    out_fig = PROJECT_ROOT / "docs" / "assets" / "fig05_knee_kinematics_and_edging.png"
    df_turns = collect_turn_kinematics(data_dir)
    print_stats_summary(df_turns)
    generate_summary_figure(data_dir, df_turns, out_fig)
