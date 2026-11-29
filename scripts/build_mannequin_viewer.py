"""
3D Mannequin Kinematics Exporter & Standalone Interactive Three.js Visualizer.

Full 4-Sensor Closed-Chain Forward Kinematics Pipeline:
  Leading Ankle -> Leading Shank (gravity roll & pitch) -> Leading Knee (ZXY flex) ->
  Leading Thigh -> Pelvis (hip ZXY) -> Trunk (trunk ZXY) -> Shoulders & Helmeted Head.

Includes:
  - 6 OPAL Athletes (atleta_01..atleta_06)
  - 19 Total Clips: 6 x statica (0° reference), 13 x discesa (14s slalom carving windows)
  - Interactive Edge Switch (Ek) and Gate Passage (Gk) markers in 3D scene and 2D timeline
  - Dual Athlete & Trial dropdown selectors
  - 6 DoF Isolation Toggles
  - Semi-transparent ghost trailing leg
"""

import argparse
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dead_reckoning import InertialDeadReckoner
from src.dynamics import BodyDynamics
from src.kinematics import (
    JointKinematics,
    _TRUE_ISB_ROTATIONS,
    compute_mean_quaternion,
    to_scipy_quat,
)
from src.loader import DataLoader
from src.segmentation import detect_turns

DEST_PATHS = [
    PROJECT_ROOT / "docs" / "assets" / "snowboard_mannequin_3d.html",
]
PUBLIC_DEMO_DEST = PROJECT_ROOT / "docs" / "assets" / "mannequin_demo_3d.html"

PUBLIC_NOMINAL_ANTHROPOMETRY = {
    "shankLen": 0.43,
    "thighLen": 0.44,
    "spineLen": 0.51,
    "headRadius": 0.11,
    "stanceWidth": 0.49,
}

ATHLETE_METADATA = {
    "atleta_01": {"label": "atleta_01 (Pro, Regular, 6 sens.)", "category": "Pro", "stance": "regular"},
    "atleta_02": {"label": "atleta_02 (Pro, Goofy, 4 sens.)", "category": "Pro", "stance": "goofy"},
    "atleta_03": {"label": "atleta_03 (Pro, Regular, 7 sens.)", "category": "Pro", "stance": "regular"},
    "atleta_04": {"label": "atleta_04 (Amateur, Goofy, 7 sens. - gyro bias repaired)", "category": "Amateur", "stance": "goofy"},
    "atleta_05": {"label": "atleta_05 (Amateur, Goofy, 4 sens.)", "category": "Amateur", "stance": "goofy"},
    "atleta_06": {"label": "atleta_06 (Amateur, Regular, 4 sens.)", "category": "Amateur", "stance": "regular"},
}


def _compute_static_posture_angles(stat, stance: str) -> tuple[float, float]:
    """
    Computes static upright leading-leg ankle dorsiflexion and knee flexion [deg]
    from the athlete's `statica` calibration trial using `_TRUE_ISB_ROTATIONS`.
    """
    side = "r" if stance == "goofy" else "l"
    shank_key = f"shank_{side}"
    thigh_key = f"thigh_{side}"
    if stat is None or shank_key not in stat.sensors or thigh_key not in stat.sensors:
        return 16.0, 22.0

    jk = JointKinematics(stat, stance=stance, static_trial=stat)
    qs_sh, sh_rec = jk._get_healthy_quat(shank_key, stat)
    qs_th, th_rec = jk._get_healthy_quat(thigh_key, stat)
    if qs_sh is None or qs_th is None:
        return 16.0, 22.0

    if sh_rec and not th_rec:
        qs_sh = jk._align_reconstructed_yaw_to_partner(qs_sh, shank_key, qs_th, thigh_key)
    elif th_rec and not sh_rec:
        qs_th = jk._align_reconstructed_yaw_to_partner(qs_th, thigh_key, qs_sh, shank_key)

    r_sh = R.from_quat(to_scipy_quat(compute_mean_quaternion(qs_sh))) * R.from_matrix(
        _TRUE_ISB_ROTATIONS[shank_key]
    )
    r_th = R.from_quat(to_scipy_quat(compute_mean_quaternion(qs_th))) * R.from_matrix(
        _TRUE_ISB_ROTATIONS[thigh_key]
    )
    x_sh = r_sh.apply([1.0, 0.0, 0.0])
    x_sh[2] = 0.0
    norm_x = float(np.linalg.norm(x_sh))
    x_sh = (x_sh / norm_x) if norm_x > 1e-6 else np.array([1.0, 0.0, 0.0])
    y_sh = r_sh.apply([0.0, 1.0, 0.0])
    ankle_deg = float(np.clip(np.rad2deg(np.arctan2(np.dot(y_sh, x_sh), y_sh[2])), 10.0, 28.0))
    knee_deg = float(np.clip(-(r_th.inv() * r_sh).as_euler("ZXY", degrees=True)[0], 15.0, 32.0))
    return ankle_deg, knee_deg


def _extract_descent_clip(
    ath,
    tname: str,
    stat,
    anthro: dict,
    *,
    clip_id: str,
    athlete_id: str,
    athlete_label: str,
    trial_type: str,
    trial_label: str,
    title: str,
    category: str,
    static_ankle_deg: float = 16.0,
    static_knee_deg: float = 22.0,
) -> dict:
    """Extracts a downsampled (~25 Hz) descent clip with 3D ISB + Seel functional kinematics."""
    stance = ath.stance
    trial = ath[tname]
    kin = JointKinematics(trial, stance=stance, static_trial=stat).process()
    turns = detect_turns(trial, stance=stance)
    dyn = BodyDynamics(trial, stance=stance).process(
        turns=turns, edging_roll_deg=kin.shank_edging_roll_deg
    )
    first_sens = trial.sensors[list(trial.sensors.keys())[0]]
    dr = InertialDeadReckoner(fs=first_sens.fs).process(
        dyn, turns=turns, edging_roll_deg=kin.shank_edging_roll_deg
    )
    t_total = first_sens.duration

    if turns:
        t_start = max(0.0, round(turns[0].start_time - 0.5, 2))
        t_end = min(t_total, round(turns[-1].end_time + 0.5, 2))
    else:
        t_start = 0.0
        t_end = t_total

    m = (kin.time >= t_start) & (kin.time <= t_end)
    idx_d = np.where(m)[0][::5]  # ~25.6 Hz (step=5 from 128 Hz)
    t_d = np.round(kin.time[idx_d] - t_start, 2).tolist()

    win_turns = [t for t in turns if t.start_time <= t_end and t.end_time >= t_start]
    gates = [
        {
            "t": round(float(t.gate_time - t_start), 2),
            "label": f"G{t.turn_index}",
            "turn_type": t.turn_type,
            "index": t.turn_index,
        }
        for t in win_turns if t_start <= t.gate_time <= t_end
    ]
    edges = [
        {
            "t": round(float(t.start_time - t_start), 2),
            "label": f"E{t.turn_index}",
            "turn_type": t.turn_type,
            "index": t.turn_index,
        }
        for t in win_turns if t_start <= t.start_time <= t_end
    ]
    turns_summary = [
        {
            "index": t.turn_index,
            "type": t.turn_type,
            "start_t": round(float(max(0.0, t.start_time - t_start)), 2),
            "gate_t": round(float(t.gate_time - t_start), 2),
            "end_t": round(float(min(t_d[-1], t.end_time - t_start)), 2),
        }
        for t in win_turns
    ]

    x_dr_win = dr.x_piste_m[idx_d] - dr.x_piste_m[idx_d[0]]

    return {
        "id": clip_id,
        "athlete_id": athlete_id,
        "athlete_label": athlete_label,
        "trial_type": trial_type,
        "trial_label": trial_label,
        "anthropometry": anthro,
        "title": title,
        "category": category,
        "stance": stance,
        "is_static": False,
        "static_ankle_deg": static_ankle_deg,
        "static_knee_deg": static_knee_deg,
        "duration": t_d[-1],
        "n_samples": len(t_d),
        "t": t_d,
        "v_com_kmh": np.round(dyn.v_com_kmh[idx_d], 1).tolist(),
        "g_load": np.round(dyn.g_load[idx_d], 2).tolist(),
        "x_dr": np.round(x_dr_win, 3).tolist(),
        "z_dr": np.round(dr.z_piste_m[idx_d], 3).tolist(),
        "psi_board_rad": np.round(np.deg2rad(dr.psi_board_deg[idx_d]), 4).tolist(),
        "slip_deg": np.round(dr.slip_angle_deg[idx_d], 1).tolist(),
        "edging_deg": np.round(kin.shank_edging_roll_deg[idx_d], 2).tolist(),
        "pitch_deg": (
            np.round(kin.shank_pitch_deg[idx_d], 2).tolist()
            if kin.shank_pitch_deg is not None
            else [0.0] * len(t_d)
        ),
        "tilt_deg": np.round(kin.shank_tilt_deg[idx_d], 2).tolist(),
        "knee_lead": (
            np.round(kin.knee_angles_deg[idx_d], 2).tolist()
            if kin.knee_angles_deg is not None
            else [[0.0, 0.0, 0.0]] * len(t_d)
        ),
        "hip_lead": (
            np.round(kin.hip_angles_deg[idx_d], 2).tolist()
            if kin.hip_angles_deg is not None
            else [[0.0, 0.0, 0.0]] * len(t_d)
        ),
        "trunk": (
            np.round(kin.trunk_angles_deg[idx_d], 2).tolist()
            if kin.trunk_angles_deg is not None
            else [[0.0, 0.0, 0.0]] * len(t_d)
        ),
        "trunk_board": (
            np.round(kin.trunk_board_angles_deg[idx_d], 2).tolist()
            if kin.trunk_board_angles_deg is not None
            else [[0.0, 0.0, 0.0]] * len(t_d)
        ),
        "gates": gates,
        "edges": edges,
        "turns": turns_summary,
    }


def extract_all_clips(data_root: Path) -> dict:
    """Extracts downsampled kinematic time series for all 19 trials across 6 athletes."""
    loader = DataLoader(str(data_root))
    opal_df = loader.trials_index[loader.trials_index["system"] == "OPAL"]
    clips = {}

    for aid in sorted(opal_df["athlete_id"].unique()):
        ath = loader.load_athlete(aid)
        stat = ath.trials["statica"]
        stance = ath.stance
        meta = ATHLETE_METADATA.get(aid, {"label": aid, "category": ath.category, "stance": stance})

        anthro = {
            "shankLen": round((ath.shank_length_cm or 43.0) / 100.0, 3),
            "thighLen": round((ath.thigh_length_cm or 44.0) / 100.0, 3),
            "spineLen": round((ath.trunk_length_cm or 51.0) / 100.0, 3),
            "headRadius": round(((ath.head_length_cm or 32.0) / 100.0) * 0.34, 3),
            "stanceWidth": round((ath.binding_distance_cm or 49.0) / 100.0, 3),
        }

        # 1. Static reference clip (~32 Hz, step=4 from 128 Hz)
        raw_ankle, raw_knee = _compute_static_posture_angles(stat, stance)
        stat_ankle = round(raw_ankle, 1)
        stat_knee = round(raw_knee, 1)

        kin_stat = JointKinematics(stat, stance=stance, static_trial=stat).process()
        idx_s = np.arange(0, min(len(kin_stat.time), 1000), 4)
        t_s = np.round(kin_stat.time[idx_s] - kin_stat.time[0], 2).tolist()

        clips[f"{aid}_statica"] = {
            "id": f"{aid}_statica",
            "athlete_id": aid,
            "athlete_label": meta["label"],
            "trial_type": "statica",
            "anthropometry": anthro,
            "trial_label": "statica (0° Reference)",
            "title": f"{aid} — statica (0.00° Anatomical Reference)",
            "category": meta["category"],
            "stance": stance,
            "is_static": True,
            "static_ankle_deg": stat_ankle,
            "static_knee_deg": stat_knee,
            "duration": t_s[-1],
            "n_samples": len(t_s),
            "t": t_s,
            "v_com_kmh": [0.0] * len(t_s),
            "g_load": [1.0] * len(t_s),
            "slip_deg": [0.0] * len(t_s),
            "edging_deg": np.round(kin_stat.shank_edging_roll_deg[idx_s], 2).tolist(),
            "pitch_deg": (
                np.round(kin_stat.shank_pitch_deg[idx_s], 2).tolist()
                if kin_stat.shank_pitch_deg is not None
                else [0.0] * len(t_s)
            ),
            "tilt_deg": np.round(kin_stat.shank_tilt_deg[idx_s], 2).tolist(),
            "knee_lead": (
                np.round(kin_stat.knee_angles_deg[idx_s], 2).tolist()
                if kin_stat.knee_angles_deg is not None
                else [[0.0, 0.0, 0.0]] * len(t_s)
            ),
            "hip_lead": (
                np.round(kin_stat.hip_angles_deg[idx_s], 2).tolist()
                if kin_stat.hip_angles_deg is not None
                else [[0.0, 0.0, 0.0]] * len(t_s)
            ),
            "trunk": (
                np.round(kin_stat.trunk_angles_deg[idx_s], 2).tolist()
                if kin_stat.trunk_angles_deg is not None
                else [[0.0, 0.0, 0.0]] * len(t_s)
            ),
            "trunk_board": (
                np.round(kin_stat.trunk_board_angles_deg[idx_s], 2).tolist()
                if kin_stat.trunk_board_angles_deg is not None
                else [[0.0, 0.0, 0.0]] * len(t_s)
            ),
            "gates": [],
            "edges": [],
            "turns": [],
        }

        # 2. Descent carving runs
        for tname in ath.trials:
            if "discesa" in tname:
                cid = f"{aid}_{tname}"
                clips[cid] = _extract_descent_clip(
                    ath,
                    tname,
                    stat,
                    anthro,
                    clip_id=cid,
                    athlete_id=aid,
                    athlete_label=meta["label"],
                    trial_type=tname,
                    trial_label=tname,
                    title=f"{aid} — {tname} ({meta['category']}, {stance.capitalize()})",
                    category=meta["category"],
                    static_ankle_deg=stat_ankle,
                    static_knee_deg=stat_knee,
                )

    return clips


def extract_public_demo_clips(data_root: Path) -> dict:
    """Extracts 2 anonymized descent clips (1 Pro, 1 Amateur) for the public GitHub demo."""
    loader = DataLoader(str(data_root))
    specs = [
        {
            "src_aid": "atleta_01",
            "src_trial": "discesa_1",
            "athlete_id": "pro_sample",
            "athlete_label": "World Cup Pro (Regular)",
            "trial_type": "slalom_run",
            "trial_label": "Slalom Run",
            "title": "World Cup Pro — Carved Slalom Run (Regular)",
            "category": "Pro",
        },
        {
            "src_aid": "atleta_05",
            "src_trial": "discesa_1",
            "athlete_id": "amateur_sample",
            "athlete_label": "Amateur (Goofy)",
            "trial_type": "slalom_run",
            "trial_label": "Slalom Run",
            "title": "Amateur — Slalom Run (Goofy)",
            "category": "Amateur",
        },
    ]

    clips = {}
    for spec in specs:
        ath = loader.load_athlete(spec["src_aid"])
        stat = ath.trials["statica"]
        raw_ankle, raw_knee = _compute_static_posture_angles(stat, ath.stance)
        cid = f"{spec['athlete_id']}_{spec['trial_type']}"
        clips[cid] = _extract_descent_clip(
            ath,
            spec["src_trial"],
            stat,
            dict(PUBLIC_NOMINAL_ANTHROPOMETRY),
            clip_id=cid,
            athlete_id=spec["athlete_id"],
            athlete_label=spec["athlete_label"],
            trial_type=spec["trial_type"],
            trial_label=spec["trial_label"],
            title=spec["title"],
            category=spec["category"],
            static_ankle_deg=int(round(raw_ankle)),
            static_knee_deg=int(round(raw_knee)),
        )
    return clips


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Snowboard World Cup Telemetry — 3D Articulated Mannequin Visualizer</title>
  <!-- Three.js & OrbitControls from CDN -->
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
  <style>
    :root {
      --bg-dark: #0a0d14;
      --card-bg: rgba(18, 24, 34, 0.90);
      --card-border: rgba(48, 54, 61, 0.85);
      --text-main: #f0f6fc;
      --text-muted: #8b949e;
      --accent-blue: #388bfd;
      --accent-red: #f85149;
      --accent-green: #3fb950;
      --accent-purple: #a371f7;
      --accent-amber: #d29922;
      --accent-cyan: #00d2ff;
      --font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      user-select: none;
    }
    body {
      background: var(--bg-dark);
      color: var(--text-main);
      font-family: var(--font-family);
      overflow: hidden;
      width: 100vw;
      height: 100vh;
      display: flex;
      flex-direction: column;
    }

    /* Top Navigation Header */
    header {
      height: 56px;
      background: var(--card-bg);
      border-bottom: 1px solid var(--card-border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 16px;
      z-index: 10;
      backdrop-filter: blur(10px);
    }
    .header-left {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .header-title {
      font-size: 15px;
      font-weight: 700;
      color: var(--text-main);
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .badge {
      font-size: 11px;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 12px;
      background: rgba(56, 139, 253, 0.15);
      color: var(--accent-blue);
      border: 1px solid rgba(56, 139, 253, 0.3);
    }
    .selectors-group {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .select-input {
      background: #21262d;
      border: 1px solid var(--card-border);
      color: var(--text-main);
      font-size: 13px;
      font-weight: 600;
      padding: 6px 10px;
      border-radius: 6px;
      outline: none;
      cursor: pointer;
    }
    .select-input:hover {
      border-color: var(--accent-blue);
    }

    /* Main Viewport */
    #viewport-container {
      flex: 1;
      position: relative;
      overflow: hidden;
      width: 100%;
    }
    #three-canvas {
      width: 100%;
      height: 100%;
      display: block;
    }

    /* Live Turn Phase Banner */
    #phase-banner {
      position: absolute;
      top: 14px;
      left: 50%;
      transform: translateX(-50%);
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 20px;
      padding: 6px 18px;
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.3px;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.5);
      display: flex;
      align-items: center;
      gap: 10px;
      z-index: 6;
      pointer-events: none;
    }
    .phase-pill {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 10px;
      font-size: 11px;
      font-weight: 800;
      text-transform: uppercase;
    }
    .phase-frontside {
      background: rgba(46, 160, 67, 0.25);
      color: #3fb950;
      border: 1px solid rgba(46, 160, 67, 0.5);
    }
    .phase-backside {
      background: rgba(56, 139, 253, 0.25);
      color: #58a6ff;
      border: 1px solid rgba(56, 139, 253, 0.5);
    }
    .event-toast {
      padding: 2px 8px;
      border-radius: 10px;
      font-size: 11px;
      font-weight: 800;
      background: rgba(210, 153, 34, 0.25);
      color: #e3b341;
      border: 1px solid rgba(210, 153, 34, 0.6);
      animation: pulseToast 0.8s infinite alternate;
    }
    @keyframes pulseToast {
      from { transform: scale(1.0); opacity: 0.9; }
      to { transform: scale(1.06); opacity: 1.0; }
    }

    /* Floating Panels */
    .panel {
      position: absolute;
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 8px;
      padding: 12px 14px;
      backdrop-filter: blur(10px);
      z-index: 5;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    }

    /* Left Control Panel: DoF Toggles */
    #dof-panel {
      top: 14px;
      left: 14px;
      width: 250px;
    }
    .panel-title {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: var(--text-muted);
      margin-bottom: 8px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .toggle-group {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .toggle-label {
      font-size: 12px;
      display: flex;
      align-items: center;
      gap: 8px;
      cursor: pointer;
      color: #c9d1d9;
    }
    .toggle-label input {
      cursor: pointer;
      accent-color: var(--accent-blue);
    }
    .chain-info {
      font-size: 10px;
      color: var(--accent-cyan);
      margin-top: 8px;
      padding: 6px 8px;
      background: rgba(0, 210, 255, 0.08);
      border-radius: 4px;
      border: 1px solid rgba(0, 210, 255, 0.2);
      line-height: 1.4;
    }
    .cam-btns {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 5px;
      margin-top: 8px;
    }
    .btn-small {
      background: #21262d;
      border: 1px solid var(--card-border);
      color: var(--text-main);
      font-size: 11px;
      padding: 4px 6px;
      border-radius: 4px;
      cursor: pointer;
      font-weight: 600;
    }
    .btn-small:hover {
      background: #30363d;
      border-color: var(--accent-blue);
    }

    /* Right Telemetry Card */
    #telemetry-panel {
      top: 14px;
      right: 14px;
      width: 280px;
    }
    .telem-row {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      padding: 3px 0;
      border-bottom: 1px solid rgba(48, 54, 61, 0.4);
    }
    .telem-row:last-child {
      border-bottom: none;
    }
    .telem-key {
      color: var(--text-muted);
    }
    .telem-val {
      font-weight: 600;
      font-variant-numeric: tabular-nums;
    }

    /* Bottom Playback Dock & Synchronized Chart */
    #bottom-dock {
      background: var(--card-bg);
      border-top: 1px solid var(--card-border);
      padding: 8px 16px 10px;
      z-index: 10;
      backdrop-filter: blur(10px);
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .playback-bar {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .play-btn {
      background: var(--accent-blue);
      border: none;
      color: white;
      width: 32px;
      height: 32px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 14px;
      cursor: pointer;
      box-shadow: 0 2px 6px rgba(56, 139, 253, 0.4);
    }
    .play-btn:hover {
      background: #4a9eff;
    }
    .speed-btn-group {
      display: flex;
      border: 1px solid var(--card-border);
      border-radius: 6px;
      overflow: hidden;
    }
    .speed-btn {
      background: #21262d;
      border: none;
      color: var(--text-muted);
      padding: 4px 8px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }
    .speed-btn.active {
      background: #388bfd;
      color: white;
    }
    .timeline-container {
      flex: 1;
      position: relative;
      display: flex;
      flex-direction: column;
    }
    .timeline-slider {
      width: 100%;
      height: 6px;
      -webkit-appearance: none;
      background: #30363d;
      border-radius: 3px;
      outline: none;
      cursor: pointer;
    }
    .timeline-slider::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 14px;
      height: 14px;
      border-radius: 50%;
      background: var(--accent-blue);
      cursor: pointer;
      box-shadow: 0 0 6px rgba(56, 139, 253, 0.8);
    }
    .time-readout {
      font-size: 12px;
      font-variant-numeric: tabular-nums;
      font-weight: 600;
      color: #c9d1d9;
      min-width: 80px;
      text-align: right;
    }

    /* 2D Synchronized Canvas Chart */
    .chart-container {
      width: 100%;
      height: 66px;
      position: relative;
      background: rgba(10, 13, 20, 0.9);
      border: 1px solid rgba(48, 54, 61, 0.6);
      border-radius: 4px;
      overflow: hidden;
      cursor: crosshair;
    }
    #chart-canvas {
      width: 100%;
      height: 100%;
      display: block;
    }
    .chart-legend {
      position: absolute;
      top: 3px;
      right: 6px;
      display: flex;
      gap: 10px;
      font-size: 10px;
      font-weight: 600;
      background: rgba(13, 17, 23, 0.85);
      padding: 2px 6px;
      border-radius: 4px;
      border: 1px solid var(--card-border);
    }
  </style>
</head>
<body>
  <!-- Header -->
  <header>
    <div class="header-left">
      <div class="header-title">
        🏂 Snowboard Telemetry 3D Mannequin
        <span class="badge">4-Sensor ISB Chain • 20 Hz</span>
      </div>
    </div>
    <div class="selectors-group">
      <select id="athlete-select" class="select-input"></select>
      <select id="trial-select" class="select-input"></select>
    </div>
  </header>

  <!-- Main Viewport -->
  <div id="viewport-container">
    <canvas id="three-canvas"></canvas>

    <!-- Top Phase & Event Banner -->
    <div id="phase-banner">
      <span id="banner-turn-label">Loading...</span>
      <span id="banner-toast" style="display: none;"></span>
    </div>

    <!-- Left Control Panel: Solver & DoF Toggles -->
    <div id="dof-panel" class="panel">


      <div class="panel-title">Degrees of Freedom Isolation</div>
      <div class="toggle-group">
        <label class="toggle-label">
          <input type="checkbox" id="dof-edging" checked>
          <span>Board / Shank Edging (Roll)</span>
        </label>
        <label class="toggle-label">
          <input type="checkbox" id="dof-pitch" checked>
          <span>Shank Pitch / Dorsiflexion (Z)</span>
        </label>
        <label class="toggle-label">
          <input type="checkbox" id="dof-knee-flex" checked>
          <span>Leading Knee Flexion (Z)</span>
        </label>
        <label class="toggle-label">
          <input type="checkbox" id="dof-hip" checked>
          <span>Leading Hip Orientation (ZXY)</span>
        </label>
        <label class="toggle-label">
          <input type="checkbox" id="dof-trunk-flex" checked>
          <span>Trunk Flexion / Lateral Bend (Z, X)</span>
        </label>
        <label class="toggle-label">
          <input type="checkbox" id="dof-trunk-tors" checked>
          <span>Trunk Axial Torsion (Y)</span>
        </label>
        <label class="toggle-label">
          <input type="checkbox" id="toggle-ghost" checked>
          <span>Trailing Leg (Ghost)</span>
        </label>
        <label class="toggle-label">
          <input type="checkbox" id="toggle-triads" checked>
          <span>ISB Anatomical Axes (RGB)</span>
        </label>
        <label class="toggle-label">
          <input type="checkbox" id="toggle-gravity" checked>
          <span>Gravity Vector (g⃗)</span>
        </label>
        <label class="toggle-label">
          <input type="checkbox" id="toggle-slope" checked>
          <span>Piste Slope (18° Val Senales)</span>
        </label>
        <label class="toggle-label">
          <input type="checkbox" id="toggle-course" checked>
          <span style="color: var(--accent-cyan); font-weight: 600;">Slalom Course &amp; CoM Motion</span>
        </label>
      </div>

      <div class="chain-info">
        ⛓️ <strong>Forward Kinematic Chain:</strong><br>
        Leading Ankle &rarr; Leading Shank &rarr; Knee &rarr; Thigh &rarr; Pelvis &rarr; Trunk &rarr; Head
      </div>

      <div class="panel-title" style="margin-top: 8px;">Camera View</div>
      <div class="cam-btns">
        <button class="btn-small" onclick="setCameraView('orbit')">Perspective</button>
        <button class="btn-small" onclick="setCameraView('front')">Front</button>
        <button class="btn-small" onclick="setCameraView('side')">Side</button>
        <button class="btn-small" onclick="setCameraView('top')">Top</button>
      </div>
    </div>

    <!-- Live Telemetry Card -->
    <div id="telemetry-panel" class="panel">
      <div class="panel-title">Live Telemetry (ISB + CoM)</div>
      <div class="telem-row">
        <span class="telem-key">Active Solver:</span>
        <span id="telem-solver" class="telem-val" style="color: var(--accent-green); font-weight: 700;">ISB + Seel Functional Hinge</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Athlete / Stance:</span>
        <span id="telem-ath-stance" class="telem-val">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Turn Phase:</span>
        <span id="telem-phase" class="telem-val">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Est. CoM Speed:</span>
        <span id="telem-vcom" class="telem-val" style="color: var(--accent-green);">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Inertial Load (G):</span>
        <span id="telem-gload" class="telem-val" style="color: var(--accent-cyan);">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Slip Angle (β):</span>
        <span id="telem-slip" class="telem-val" style="color: #f0883e;">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Edging Roll:</span>
        <span id="telem-edging" class="telem-val" style="color: var(--accent-blue);">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Pitch / Dorsiflexion:</span>
        <span id="telem-pitch" class="telem-val" style="color: var(--accent-amber);">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Total Shank Tilt:</span>
        <span id="telem-tilt" class="telem-val">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Leading Knee [Z, X, Y]:</span>
        <span id="telem-knee" class="telem-val" style="color: var(--accent-red);">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Leading Hip [Z, X, Y]:</span>
        <span id="telem-hip" class="telem-val">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Trunk (Spine) [Z, X, Y]:</span>
        <span id="telem-trunk" class="telem-val" style="color: var(--accent-purple);">-</span>
      </div>
      <div class="telem-row">
        <span class="telem-key">Trunk vs. Board [Z, X, Y]:</span>
        <span id="telem-trunk-board" class="telem-val" style="color: #f0883e;">-</span>
      </div>
    </div>
  </div>

  <!-- Bottom Dock -->
  <div id="bottom-dock">
    <div class="playback-bar">
      <button id="play-pause-btn" class="play-btn" title="Play / Pause (Space)">▶</button>
      <div class="speed-btn-group">
        <button class="speed-btn" onclick="setPlaySpeed(0.25)">0.25x</button>
        <button class="speed-btn" onclick="setPlaySpeed(0.5)">0.5x</button>
        <button class="speed-btn active" onclick="setPlaySpeed(1.0)">1x</button>
      </div>
      <div class="timeline-container">
        <input type="range" id="timeline-slider" class="timeline-slider" min="0" max="1000" value="0">
      </div>
      <div id="time-readout" class="time-readout">0.00 / 0.00 s</div>
    </div>

    <!-- Synchronized 2D Chart -->
    <div class="chart-container" id="chart-wrap">
      <canvas id="chart-canvas"></canvas>
      <div class="chart-legend">
        <span style="color: #388bfd;">— Edging Roll</span>
        <span style="color: #d29922;">— Shank Pitch</span>
        <span style="color: #3fb950; font-weight: 700;">— Knee Flexion</span>
        <span style="color: #a371f7;">— Spine (Y)</span>
        <span style="color: #f0883e;">— Trunk/Board (Y)</span>
        <span style="color: #00d2ff;">¦ Edge Switch (Ek)</span>
        <span style="color: #3fb950;">┆ Gate (Gk)</span>
      </div>
    </div>
  </div>

  <!-- Telemetry Data & Kinematics Engine -->
  <script>
    const CLIPS = __CLIPS_DATA_JSON__;

    // Populate athlete hierarchy dynamically from embedded CLIPS
    const allClipsList = Object.values(CLIPS);
    const seenAthletes = new Map();
    allClipsList.forEach(c => {
      if (!seenAthletes.has(c.athlete_id)) {
        seenAthletes.set(c.athlete_id, { id: c.athlete_id, label: c.athlete_label || c.athlete_id });
      }
    });
    const ATHLETES = Array.from(seenAthletes.values());

    const defaultClip = allClipsList.find(c => !c.is_static) || allClipsList[0];
    let currentAthleteId = defaultClip.athlete_id;
    let currentTrialType = defaultClip.trial_type;
    let currentClipId = defaultClip.id;
    let clip = CLIPS[currentClipId];

    // Playback state
    let isPlaying = true;
    let playSpeed = 1.0;
    let currentTime = 0.0;
    let lastAnimTimestamp = null;

    // Three.js scene globals
    let scene, camera, renderer, controls;
    let pisteSlopeGroup, courseGroup, boardGroup, mannequinGroup, gravityGroup, triadGroup;
    let gatePoleGroup, edgeFlashGroup;
    let meshRefs = {};

    // Standard human anatomical segment dimensions (meters)
    const SEGS = {
      boardLen: 1.62,
      boardWidth: 0.26,
      boardThick: 0.024,
      stanceWidth: 0.52,
      shankLen: 0.46,
      thighLen: 0.48,
      pelvisWidth: 0.28,
      pelvisHeight: 0.14,
      pelvisDepth: 0.16,
      spineLen: 0.48,
      chestWidth: 0.36,
      chestDepth: 0.20,
      neckLen: 0.08,
      headRadius: 0.11,
      upperArmLen: 0.30,
      forearmLen: 0.26,
    };

    // Initialize Dropdown Selectors
    const athSelect = document.getElementById("athlete-select");
    const trialSelect = document.getElementById("trial-select");

    ATHLETES.forEach(a => {
      const opt = document.createElement("option");
      opt.value = a.id;
      opt.textContent = a.label;
      athSelect.appendChild(opt);
    });
    athSelect.value = currentAthleteId;

    function populateTrialDropdown(aid, preferredTrial) {
      trialSelect.innerHTML = "";
      const athleteClips = Object.values(CLIPS).filter(c => c.athlete_id === aid);
      const availableTrials = athleteClips.map(c => c.trial_type);

      athleteClips.forEach(c => {
        const opt = document.createElement("option");
        opt.value = c.trial_type;
        opt.textContent = c.trial_label || c.trial_type;
        trialSelect.appendChild(opt);
      });

      if (availableTrials.includes(preferredTrial)) {
        trialSelect.value = preferredTrial;
      } else {
        trialSelect.value = availableTrials[0];
      }
    }

    athSelect.addEventListener("change", (e) => {
      currentAthleteId = e.target.value;
      populateTrialDropdown(currentAthleteId, currentTrialType);
      currentTrialType = trialSelect.value;
      switchClip(`${currentAthleteId}_${currentTrialType}`);
    });

    trialSelect.addEventListener("change", (e) => {
      currentTrialType = e.target.value;
      switchClip(`${currentAthleteId}_${currentTrialType}`);
    });

    populateTrialDropdown(currentAthleteId, currentTrialType);

    // Initialize Three.js Scene
    function initScene() {
      const container = document.getElementById("viewport-container");
      const canvas = document.getElementById("three-canvas");

      scene = new THREE.Scene();
      scene.background = new THREE.Color(0x0a0f18);
      scene.fog = new THREE.FogExp2(0x0a0f18, 0.020);

      camera = new THREE.PerspectiveCamera(45, container.clientWidth / container.clientHeight, 0.1, 120);
      camera.position.set(3.0, 2.2, 3.2);

      renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true });
      renderer.setPixelRatio(window.devicePixelRatio);
      renderer.setSize(container.clientWidth, container.clientHeight);
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;

      controls = new THREE.OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.target.set(0, 0.85, 0);

      // Lights
      const hemiLight = new THREE.HemisphereLight(0xddeeff, 0x111622, 0.7);
      scene.add(hemiLight);

      const dirLight = new THREE.DirectionalLight(0xffffff, 0.9);
      dirLight.position.set(6, 12, 8);
      dirLight.castShadow = true;
      dirLight.shadow.mapSize.width = 1024;
      dirLight.shadow.mapSize.height = 1024;
      dirLight.shadow.camera.near = 0.5;
      dirLight.shadow.camera.far = 25;
      dirLight.shadow.bias = -0.001;
      scene.add(dirLight);

      // Piste Slope Group (can be tilted -18° to match Val Senales downhill slope)
      pisteSlopeGroup = new THREE.Group();
      scene.add(pisteSlopeGroup);

      // Snow ground plane (extended along slope)
      const groundGeo = new THREE.PlaneGeometry(400, 60);
      const groundMat = new THREE.MeshStandardMaterial({
        color: 0xe8f0f8,
        roughness: 0.85,
        metalness: 0.08,
      });
      const ground = new THREE.Mesh(groundGeo, groundMat);
      ground.rotation.x = -Math.PI / 2;
      ground.receiveShadow = true;
      pisteSlopeGroup.add(ground);

      // Stationary studio grid (visible when static reference or when course motion is toggled off)
      const grid = new THREE.GridHelper(20, 20, 0x7799bb, 0x1a2636);
      grid.position.y = 0.002;
      pisteSlopeGroup.add(grid);
      meshRefs.staticGrid = grid;

      // Dynamic Scrolling Course Container (moves uphill at CoM speed v_x(t))
      courseGroup = new THREE.Group();
      pisteSlopeGroup.add(courseGroup);

      // Build 3D objects scaled to athlete's CSV anthropometry
      applyAnthropometry(clip);
      buildEnvironmentMarkers();
      buildSnowboard();
      buildMannequin();
      buildTurnEventMarkers();

      window.addEventListener("resize", onWindowResize);
    }

    function applyAnthropometry(c) {
      if (!c || !c.anthropometry) return;
      const a = c.anthropometry;
      if (a.shankLen) SEGS.shankLen = a.shankLen;
      if (a.thighLen) SEGS.thighLen = a.thighLen;
      if (a.spineLen) SEGS.spineLen = a.spineLen;
      if (a.headRadius) SEGS.headRadius = a.headRadius;
      if (a.stanceWidth) SEGS.stanceWidth = a.stanceWidth;
    }

    function rebuildRigForClip(c) {
      applyAnthropometry(c);
      if (boardGroup) pisteSlopeGroup.remove(boardGroup);
      if (mannequinGroup) pisteSlopeGroup.remove(mannequinGroup);
      if (triadGroup) pisteSlopeGroup.remove(triadGroup);
      buildSnowboard();
      buildMannequin();
    }

    // Gravity Reference Arrow
    function buildEnvironmentMarkers() {
      gravityGroup = new THREE.Group();

      const gOrigin = new THREE.Vector3(-1.6, 2.0, 1.0);
      const gDir = new THREE.Vector3(0, -1, 0);
      const arrow = new THREE.ArrowHelper(gDir, gOrigin, 1.2, 0x3fb950, 0.22, 0.12);
      gravityGroup.add(arrow);

      const gSphere = new THREE.Mesh(
        new THREE.SphereGeometry(0.045, 16, 16),
        new THREE.MeshBasicMaterial({ color: 0x3fb950 })
      );
      gSphere.position.copy(gOrigin);
      gravityGroup.add(gSphere);

      scene.add(gravityGroup);
    }

    // Slalom Gate Pole and Edge Change Indicator in 3D Scene
    function buildTurnEventMarkers() {
      // Stationary fallback gate pole (used only when course motion toggle is off)
      gatePoleGroup = new THREE.Group();
      const poleGeo = new THREE.CylinderGeometry(0.025, 0.025, 1.8, 16);
      const poleMat = new THREE.MeshStandardMaterial({
        color: 0x3fb950,
        emissive: 0x1b5e20,
        roughness: 0.4,
      });
      const pole = new THREE.Mesh(poleGeo, poleMat);
      pole.position.y = 0.9;
      gatePoleGroup.add(pole);

      const flagGeo = new THREE.PlaneGeometry(0.35, 0.25);
      const flagMat = new THREE.MeshBasicMaterial({ color: 0x2ea043, side: THREE.DoubleSide });
      const flag = new THREE.Mesh(flagGeo, flagMat);
      flag.position.set(0.18, 1.6, 0);
      gatePoleGroup.add(flag);

      gatePoleGroup.position.set(0.6, 0, 0.85);
      gatePoleGroup.visible = false;
      pisteSlopeGroup.add(gatePoleGroup);
      meshRefs.gatePole = gatePoleGroup;
      meshRefs.gatePoleMat = poleMat;

      // Edge Change Indicator (glowing ring under board)
      edgeFlashGroup = new THREE.Group();
      const ringGeo = new THREE.RingGeometry(0.25, 0.38, 32);
      const ringMat = new THREE.MeshBasicMaterial({
        color: 0x00d2ff,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.0,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.012;
      edgeFlashGroup.add(ring);
      pisteSlopeGroup.add(edgeFlashGroup);
      meshRefs.edgeRingMat = ringMat;
    }

    // Builds the full 3D Slalom Course (scrolling snow grid, FIS gates Gk, edge markers Ek, and carved snow tracks)
    function rebuildSlalomCourse(c) {
      while (courseGroup.children.length > 0) {
        courseGroup.remove(courseGroup.children[0]);
      }
      meshRefs.carveLine1 = null;
      meshRefs.carveLine2 = null;

      const n = c.t.length;
      if (c.is_static || n < 2) {
        c.x_piste = new Array(n).fill(0);
        c.z_piste = new Array(n).fill(0);
        c.heading_rad = new Array(n).fill(0);
        return;
      }

      const s = (c.stance === "regular") ? 1 : -1;
      let xPiste = new Array(n).fill(0);
      let zSmooth = new Array(n).fill(0);
      let headingRad = new Array(n).fill(0);

      if (c.x_dr && c.z_dr && c.psi_board_rad && c.x_dr.length === n) {
        // Real Inertial Dead Reckoning trajectory from src/dead_reckoning.py
        // Negate z_dr so positive edging (+Z lean) occurs on the -Z side curving inward toward 0
        xPiste = c.x_dr;
        zSmooth = c.z_dr.map(v => -v);
        headingRad = c.psi_board_rad;
      } else {
        // Fallback harmonic curve if DR data is absent
        const anchors = [];
        if (c.gates && c.gates.length > 0) {
          const sortedGates = [...c.gates].sort((a, b) => a.t - b.t);
          anchors.push({ t: sortedGates[0].t - 2.0, z: 0.0 });
          sortedGates.forEach(g => {
            const leanSign = (g.turn_type === "frontside") ? s : -s;
            anchors.push({ t: g.t, z: -leanSign * 1.65 });
          });
          anchors.push({ t: sortedGates[sortedGates.length - 1].t + 2.0, z: 0.0 });
        } else {
          anchors.push({ t: 0.0, z: 0.0 }, { t: c.duration, z: 0.0 });
        }

        const zRaw = new Array(n).fill(0);
        for (let i = 0; i < n; i++) {
          const ti = c.t[i];
          if (ti <= anchors[0].t) {
            zRaw[i] = anchors[0].z;
          } else if (ti >= anchors[anchors.length - 1].t) {
            zRaw[i] = anchors[anchors.length - 1].z;
          } else {
            for (let k = 0; k < anchors.length - 1; k++) {
              const a0 = anchors[k], a1 = anchors[k + 1];
              if (ti >= a0.t && ti <= a1.t) {
                const u = (ti - a0.t) / Math.max(0.01, a1.t - a0.t);
                zRaw[i] = a0.z + (a1.z - a0.z) * 0.5 * (1.0 - Math.cos(Math.PI * u));
                break;
              }
            }
          }
        }

        for (let i = 0; i < n; i++) {
          let sum = 0, cnt = 0;
          for (let d = -2; d <= 2; d++) {
            const j = Math.max(0, Math.min(n - 1, i + d));
            sum += zRaw[j];
            cnt++;
          }
          zSmooth[i] = sum / cnt;
        }

        for (let i = 1; i < n; i++) {
          const dt = Math.max(0.005, c.t[i] - c.t[i - 1]);
          const vMs = (c.v_com_kmh ? c.v_com_kmh[i] : 40.0) / 3.6;
          const vz = (zSmooth[i] - zSmooth[i - 1]) / dt;
          const vx = Math.sqrt(Math.max(vMs * vMs - vz * vz, (0.65 * vMs) * (0.65 * vMs)));
          xPiste[i] = xPiste[i - 1] + vx * dt;
          headingRad[i] = -Math.atan2(vz, vx);
        }
        headingRad[0] = headingRad[1] || 0;
      }

      c.x_piste = xPiste;
      c.z_piste = zSmooth;
      c.heading_rad = headingRad;

      // Helper to evaluate (x, z) at any timestamp tEvent
      const evalXZ = (tEv) => {
        let i0 = 0;
        while (i0 < n - 1 && c.t[i0 + 1] <= tEv) i0++;
        const i1 = Math.min(i0 + 1, n - 1);
        const dt = c.t[i1] - c.t[i0];
        const f = dt > 0 ? (tEv - c.t[i0]) / dt : 0;
        return {
          x: xPiste[i0] * (1 - f) + xPiste[i1] * f,
          z: zSmooth[i0] * (1 - f) + zSmooth[i1] * f,
        };
      };

      const maxCourseX = (xPiste[n - 1] || 160) + 30;

      // 3. Scrolling Piste Corridor & Cross-Lines every 2.0m
      const gridVerts = [];
      const majorVerts = [];
      for (let x = -15; x <= maxCourseX; x += 2.0) {
        const targetArr = (Math.abs(x % 10) < 0.01) ? majorVerts : gridVerts;
        targetArr.push(x, 0.004, -4.5, x, 0.004, 4.5);
      }
      // Longitudinal lane lines
      for (let z = -3.0; z <= 3.0; z += 1.5) {
        gridVerts.push(-15, 0.004, z, maxCourseX, 0.004, z);
      }
      const gridGeo = new THREE.BufferGeometry();
      gridGeo.setAttribute("position", new THREE.Float32BufferAttribute(gridVerts, 3));
      courseGroup.add(new THREE.LineSegments(gridGeo, new THREE.LineBasicMaterial({ color: 0x3b506b, transparent: true, opacity: 0.45 })));

      const majorGeo = new THREE.BufferGeometry();
      majorGeo.setAttribute("position", new THREE.Float32BufferAttribute(majorVerts, 3));
      courseGroup.add(new THREE.LineSegments(majorGeo, new THREE.LineBasicMaterial({ color: 0x58a6ff, transparent: true, opacity: 0.65 })));

      // Left/Right FIS Course Corridor Boundary Lines (Z = +-3.3m)
      const leftBorderGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-15, 0.008, -3.3),
        new THREE.Vector3(maxCourseX, 0.008, -3.3),
      ]);
      const rightBorderGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-15, 0.008, 3.3),
        new THREE.Vector3(maxCourseX, 0.008, 3.3),
      ]);
      courseGroup.add(new THREE.Line(leftBorderGeo, new THREE.LineBasicMaterial({ color: 0xf85149, transparent: true, opacity: 0.55 })));
      courseGroup.add(new THREE.Line(rightBorderGeo, new THREE.LineBasicMaterial({ color: 0x388bfd, transparent: true, opacity: 0.55 })));

      // 4. Ideal Trajectory Guide & Live Carved Dual-Edge Snow Grooves
      const idealPts = [];
      const carvePts1 = [];
      const carvePts2 = [];
      for (let i = 0; i < n; i++) {
        idealPts.push(new THREE.Vector3(xPiste[i], 0.009, zSmooth[i]));
        carvePts1.push(new THREE.Vector3(xPiste[i], 0.015, zSmooth[i] - 0.09));
        carvePts2.push(new THREE.Vector3(xPiste[i], 0.015, zSmooth[i] + 0.09));
      }
      const idealGeo = new THREE.BufferGeometry().setFromPoints(idealPts);
      courseGroup.add(new THREE.Line(idealGeo, new THREE.LineBasicMaterial({ color: 0x7799bb, transparent: true, opacity: 0.35 })));

      const carveGeo1 = new THREE.BufferGeometry().setFromPoints(carvePts1);
      const carveGeo2 = new THREE.BufferGeometry().setFromPoints(carvePts2);
      const carveMat1 = new THREE.LineBasicMaterial({ color: 0x00d2ff, linewidth: 2 });
      const carveMat2 = new THREE.LineBasicMaterial({ color: 0x388bfd, linewidth: 2 });
      meshRefs.carveLine1 = new THREE.Line(carveGeo1, carveMat1);
      meshRefs.carveLine2 = new THREE.Line(carveGeo2, carveMat2);
      courseGroup.add(meshRefs.carveLine1);
      courseGroup.add(meshRefs.carveLine2);

      // 5. All Slalom Gates (Gk) planted along the slope
      if (c.gates) {
        c.gates.forEach((g, idx) => {
          const pos = evalXZ(g.t);
          let iEdge = 0;
          while (iEdge < n - 1 && c.t[iEdge + 1] <= g.t) iEdge++;
          const edgeAtGate = c.edging_deg ? c.edging_deg[iEdge] : ((g.turn_type === "frontside") ? s : -s);
          const leanSign = (edgeAtGate >= 0) ? 1 : -1;
          const poleZ = pos.z + leanSign * 0.65;
          const isRed = (idx % 2 === 0);
          const gateColor = isRed ? 0xf85149 : 0x388bfd;

          const gGroup = new THREE.Group();
          gGroup.position.set(pos.x, 0, poleZ);

          // Inner stubby flex pole + outer tall pole
          const p1 = new THREE.Mesh(
            new THREE.CylinderGeometry(0.022, 0.022, 1.55, 12),
            new THREE.MeshStandardMaterial({ color: gateColor, roughness: 0.35 })
          );
          p1.position.set(0, 0.775, 0);
          gGroup.add(p1);

          const p2 = new THREE.Mesh(
            new THREE.CylinderGeometry(0.020, 0.020, 1.55, 12),
            new THREE.MeshStandardMaterial({ color: gateColor, roughness: 0.35 })
          );
          p2.position.set(0, 0.775, leanSign * 0.65);
          gGroup.add(p2);

          // FIS PGS Gate Panel Banner between poles
          const bannerGeo = new THREE.PlaneGeometry(0.65, 0.42);
          const bannerMat = new THREE.MeshBasicMaterial({
            color: gateColor,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.85,
          });
          const banner = new THREE.Mesh(bannerGeo, bannerMat);
          banner.rotation.y = Math.PI / 2;
          banner.position.set(0, 1.15, leanSign * 0.325);
          gGroup.add(banner);

          // Base ring on snow at apex
          const baseRing = new THREE.Mesh(
            new THREE.RingGeometry(0.12, 0.20, 24),
            new THREE.MeshBasicMaterial({ color: gateColor, side: THREE.DoubleSide })
          );
          baseRing.rotation.x = -Math.PI / 2;
          baseRing.position.y = 0.01;
          gGroup.add(baseRing);

          courseGroup.add(gGroup);
        });
      }

      // 6. All Edge-Switch Markers (Ek) on the snow
      if (c.edges) {
        c.edges.forEach(e => {
          const pos = evalXZ(e.t);
          const eRing = new THREE.Mesh(
            new THREE.RingGeometry(0.18, 0.28, 24),
            new THREE.MeshBasicMaterial({ color: 0x00d2ff, side: THREE.DoubleSide, transparent: true, opacity: 0.75 })
          );
          eRing.rotation.x = -Math.PI / 2;
          eRing.position.set(pos.x, 0.012, pos.z);
          courseGroup.add(eRing);
        });
      }
    }

    // Local ISB Coordinate Triad
    function createISBTriad(scale = 0.14) {
      const triad = new THREE.Group();
      // X = Red (Anterior / Forward)
      triad.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 0), scale, 0xf85149, scale * 0.35, scale * 0.2));
      // Y = Green (Superior / Upward)
      triad.add(new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 0), scale, 0x3fb950, scale * 0.35, scale * 0.2));
      // Z = Blue (Mediolateral / Left)
      triad.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, 0), scale, 0x388bfd, scale * 0.35, scale * 0.2));
      return triad;
    }

    // Snowboard with bindings
    function buildSnowboard() {
      boardGroup = new THREE.Group();

      const deckGeo = new THREE.BoxGeometry(SEGS.boardLen, SEGS.boardThick, SEGS.boardWidth);
      const deckMat = new THREE.MeshStandardMaterial({
        color: 0x111622,
        roughness: 0.3,
        metalness: 0.65,
      });
      const deck = new THREE.Mesh(deckGeo, deckMat);
      deck.position.y = SEGS.boardThick / 2;
      deck.castShadow = true;
      deck.receiveShadow = true;
      boardGroup.add(deck);

      // Livery stripes
      const stripeMatR = new THREE.MeshBasicMaterial({ color: 0xf85149 });
      const stripeMatB = new THREE.MeshBasicMaterial({ color: 0x388bfd });
      const sGeo = new THREE.BoxGeometry(SEGS.boardLen * 0.8, 0.002, 0.02);
      const stripeR = new THREE.Mesh(sGeo, stripeMatR);
      stripeR.position.set(0, SEGS.boardThick + 0.001, 0.04);
      boardGroup.add(stripeR);
      const stripeB = new THREE.Mesh(sGeo, stripeMatB);
      stripeB.position.set(0, SEGS.boardThick + 0.001, -0.04);
      boardGroup.add(stripeB);

      // Front & Rear Bindings
      meshRefs.highbacks = [];
      const bGeo = new THREE.CylinderGeometry(0.09, 0.09, 0.025, 24);
      const bMat = new THREE.MeshStandardMaterial({ color: 0x21262d, roughness: 0.5 });
      [-SEGS.stanceWidth / 2, SEGS.stanceWidth / 2].forEach(xPos => {
        const bDisc = new THREE.Mesh(bGeo, bMat);
        bDisc.position.set(xPos, SEGS.boardThick + 0.012, 0);
        boardGroup.add(bDisc);

        const hbGeo = new THREE.BoxGeometry(0.02, 0.12, 0.12);
        const hb = new THREE.Mesh(hbGeo, bMat);
        hb.position.set(xPos, SEGS.boardThick + 0.07, -0.05);
        hb.rotation.x = -0.15;
        boardGroup.add(hb);
        meshRefs.highbacks.push(hb);
      });

      pisteSlopeGroup.add(boardGroup);
    }

    // Articulated 3D Snowboarder Mannequin
    function buildMannequin() {
      mannequinGroup = new THREE.Group();
      triadGroup = new THREE.Group();

      // Bright, solid biomechanical materials for the 4 instrumented segments
      const matLeadLimb = new THREE.MeshStandardMaterial({ color: 0x2f363d, roughness: 0.45, metalness: 0.25 });
      const matLeadJoint = new THREE.MeshStandardMaterial({ color: 0x58a6ff, roughness: 0.3, metalness: 0.4 });
      const matTorso = new THREE.MeshStandardMaterial({ color: 0x1f6feb, roughness: 0.4, metalness: 0.3 });
      const matHelmet = new THREE.MeshStandardMaterial({ color: 0xf0883e, roughness: 0.2, metalness: 0.5 });
      const matGoggles = new THREE.MeshStandardMaterial({ color: 0x00d2ff, roughness: 0.1, metalness: 0.9 });
      const matGlove = new THREE.MeshStandardMaterial({ color: 0x161b22, roughness: 0.55, metalness: 0.15 });
      const matGloveAccent = new THREE.MeshStandardMaterial({ color: 0xf0883e, roughness: 0.35, metalness: 0.3 });

      // Ghost material for uninstrumented trailing leg (opacity: 0.22)
      const matGhostLimb = new THREE.MeshStandardMaterial({
        color: 0x8b949e,
        roughness: 0.6,
        transparent: true,
        opacity: 0.22,
        depthWrite: false,
      });
      const matGhostJoint = new THREE.MeshStandardMaterial({
        color: 0x58a6ff,
        roughness: 0.5,
        transparent: true,
        opacity: 0.28,
        depthWrite: false,
      });

      meshRefs.matLeadLimb = matLeadLimb;
      meshRefs.matLeadJoint = matLeadJoint;
      meshRefs.matGhostLimb = matGhostLimb;
      meshRefs.matGhostJoint = matGhostJoint;

      // 1. Pelvis Root
      const pelvisGeo = new THREE.BoxGeometry(SEGS.pelvisWidth, SEGS.pelvisHeight, SEGS.pelvisDepth);
      const pelvisMesh = new THREE.Mesh(pelvisGeo, matTorso);
      pelvisMesh.castShadow = true;
      meshRefs.pelvis = pelvisMesh;
      mannequinGroup.add(pelvisMesh);

      const pelvisTriad = createISBTriad(0.16);
      meshRefs.pelvisTriad = pelvisTriad;
      triadGroup.add(pelvisTriad);

      // 2. Torso / Spine / Chest (driven rigidly by q_trunk)
      const spineGroup = new THREE.Group();
      const chestGeo = new THREE.BoxGeometry(SEGS.chestWidth, SEGS.spineLen, SEGS.chestDepth);
      const chestMesh = new THREE.Mesh(chestGeo, matTorso);
      chestMesh.position.y = SEGS.spineLen / 2;
      chestMesh.castShadow = true;
      spineGroup.add(chestMesh);

      // Race bib
      const bibGeo = new THREE.PlaneGeometry(0.24, 0.28);
      const bibMat = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide });
      const bib = new THREE.Mesh(bibGeo, bibMat);
      bib.position.set(0, SEGS.spineLen / 2, SEGS.chestDepth / 2 + 0.002);
      spineGroup.add(bib);

      // Neck & Head (attached directly to spineGroup so it moves rigidly with q_trunk)
      const headGroup = new THREE.Group();
      headGroup.position.y = SEGS.spineLen + SEGS.neckLen;
      const headMesh = new THREE.Mesh(new THREE.SphereGeometry(SEGS.headRadius, 24, 24), matHelmet);
      headMesh.castShadow = true;
      headGroup.add(headMesh);

      const gogGeo = new THREE.BoxGeometry(0.14, 0.06, 0.06);
      const goggles = new THREE.Mesh(gogGeo, matGoggles);
      goggles.position.set(0, 0.02, SEGS.headRadius * 0.85);
      headGroup.add(goggles);
      spineGroup.add(headGroup);

      // Shoulders and Arms (Hierarchical parented joints)
      [-1, 1].forEach(side => {
        const shoulder = new THREE.Group();
        shoulder.position.set(side * (SEGS.chestWidth / 2 + 0.03), SEGS.spineLen * 0.88, 0);

        // Shoulder joint
        const shJoint = new THREE.Mesh(new THREE.SphereGeometry(0.042, 16, 16), matLeadJoint);
        shoulder.add(shJoint);

        // Upper arm group (pivoted at shoulder; +Z is front, -Y is down)
        const upperArmGroup = new THREE.Group();
        upperArmGroup.rotation.z = side * 0.42;
        upperArmGroup.rotation.x = -0.18;

        const upArmMesh = new THREE.Mesh(
          new THREE.CylinderGeometry(0.034, 0.028, SEGS.upperArmLen, 16),
          matLeadLimb
        );
        upArmMesh.position.y = -SEGS.upperArmLen / 2;
        upArmMesh.castShadow = true;
        upperArmGroup.add(upArmMesh);

        // Elbow joint (at bottom of upper arm)
        const elbowJoint = new THREE.Mesh(new THREE.SphereGeometry(0.030, 16, 16), matLeadJoint);
        elbowJoint.position.y = -SEGS.upperArmLen;
        upperArmGroup.add(elbowJoint);

        // Forearm group (pivoted at elbow)
        const forearmGroup = new THREE.Group();
        forearmGroup.position.y = -SEGS.upperArmLen;
        forearmGroup.rotation.x = -0.95; // bent forward in athletic riding stance
        forearmGroup.rotation.y = 0;
        forearmGroup.rotation.z = -side * 0.10;

        const foreArmMesh = new THREE.Mesh(
          new THREE.CylinderGeometry(0.028, 0.022, SEGS.forearmLen, 16),
          matLeadLimb
        );
        foreArmMesh.position.y = -SEGS.forearmLen / 2;
        foreArmMesh.castShadow = true;
        forearmGroup.add(foreArmMesh);

        // Sculpted alpine snowboard mitten/glove
        const handGroup = new THREE.Group();
        handGroup.position.y = -SEGS.forearmLen;

        const wristCuff = new THREE.Mesh(
          new THREE.CylinderGeometry(0.024, 0.027, 0.032, 16),
          matGlove
        );
        wristCuff.position.y = -0.008;
        wristCuff.castShadow = true;
        handGroup.add(wristCuff);

        const cuffStrap = new THREE.Mesh(
          new THREE.CylinderGeometry(0.0265, 0.0265, 0.009, 16),
          matGloveAccent
        );
        cuffStrap.position.y = 0.004;
        handGroup.add(cuffStrap);

        const mittenPalm = new THREE.Mesh(
          new THREE.SphereGeometry(0.035, 16, 16),
          matGlove
        );
        mittenPalm.scale.set(0.58, 1.42, 0.98);
        mittenPalm.position.y = -0.052;
        mittenPalm.castShadow = true;
        handGroup.add(mittenPalm);

        const dorsalAccent = new THREE.Mesh(
          new THREE.BoxGeometry(0.012, 0.014, 0.044),
          matGloveAccent
        );
        dorsalAccent.position.set(side * 0.017, -0.046, 0.0);
        handGroup.add(dorsalAccent);

        const thumbGroup = new THREE.Group();
        thumbGroup.position.set(-side * 0.016, -0.042, 0.026);
        thumbGroup.rotation.z = -side * 0.52;
        thumbGroup.rotation.x = -0.35;

        const thumbShaft = new THREE.Mesh(
          new THREE.CylinderGeometry(0.010, 0.012, 0.038, 12),
          matGlove
        );
        thumbShaft.castShadow = true;
        thumbGroup.add(thumbShaft);

        const thumbTip = new THREE.Mesh(
          new THREE.SphereGeometry(0.0105, 12, 12),
          matGlove
        );
        thumbTip.position.y = -0.019;
        thumbTip.castShadow = true;
        thumbGroup.add(thumbTip);

        handGroup.add(thumbGroup);
        forearmGroup.add(handGroup);

        upperArmGroup.add(forearmGroup);
        shoulder.add(upperArmGroup);
        spineGroup.add(shoulder);
      });

      meshRefs.spine = spineGroup;
      mannequinGroup.add(spineGroup);

      const trunkTriad = createISBTriad(0.16);
      meshRefs.trunkTriad = trunkTriad;
      triadGroup.add(trunkTriad);

      // 3. Leading & Trailing Leg Meshes
      ["lead", "trail"].forEach(role => {
        const thighMesh = new THREE.Mesh(
          new THREE.CylinderGeometry(0.055, 0.048, SEGS.thighLen, 16),
          role === "lead" ? matLeadLimb : matGhostLimb
        );
        meshRefs[`thigh_${role}`] = thighMesh;
        mannequinGroup.add(thighMesh);

        const kneeMesh = new THREE.Mesh(
          new THREE.SphereGeometry(0.052, 16, 16),
          role === "lead" ? matLeadJoint : matGhostJoint
        );
        meshRefs[`knee_${role}`] = kneeMesh;
        mannequinGroup.add(kneeMesh);

        const shankMesh = new THREE.Mesh(
          new THREE.CylinderGeometry(0.048, 0.038, SEGS.shankLen, 16),
          role === "lead" ? matLeadLimb : matGhostLimb
        );
        meshRefs[`shank_${role}`] = shankMesh;
        mannequinGroup.add(shankMesh);

        const bootMesh = new THREE.Mesh(
          new THREE.BoxGeometry(0.10, 0.10, 0.24),
          new THREE.MeshStandardMaterial({
            color: 0x161b22,
            roughness: 0.6,
            transparent: role === "trail",
            opacity: role === "trail" ? 0.25 : 1.0,
          })
        );
        meshRefs[`boot_${role}`] = bootMesh;
        mannequinGroup.add(bootMesh);

        if (role === "lead") {
          const kTriad = createISBTriad(0.14);
          meshRefs.leadKneeTriad = kTriad;
          triadGroup.add(kTriad);
        }
      });

      pisteSlopeGroup.add(mannequinGroup);
      pisteSlopeGroup.add(triadGroup);
    }

    // Helper: positions a cylinder segment between two 3D points
    function positionSegment(mesh, p1, p2) {
      const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
      mesh.position.copy(mid);
      const dir = new THREE.Vector3().subVectors(p2, p1);
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());
    }

    // Kinematics: Direct ISB Rotation Matrices + Seel Functional Knee Axis

    // Exact 4-Sensor Biomechanical Forward Kinematics Chain
    function updateMannequinPose(t) {
      if (!clip || !clip.t.length) return;

      // Telemetry interpolation index
      const n = clip.t.length;
      let idx0 = 0;
      while (idx0 < n - 1 && clip.t[idx0 + 1] <= t) idx0++;
      const idx1 = Math.min(idx0 + 1, n - 1);
      const dt = clip.t[idx1] - clip.t[idx0];
      const frac = dt > 0 ? (t - clip.t[idx0]) / dt : 0;

      const lerpVal = (arr) => arr[idx0] * (1 - frac) + arr[idx1] * frac;
      const lerpVec3 = (arr2d) => [
        arr2d[idx0][0] * (1 - frac) + arr2d[idx1][0] * frac,
        arr2d[idx0][1] * (1 - frac) + arr2d[idx1][1] * frac,
        arr2d[idx0][2] * (1 - frac) + arr2d[idx1][2] * frac,
      ];

      // Read UI DoF Toggles
      const useEdging = document.getElementById("dof-edging").checked;
      const usePitch = document.getElementById("dof-pitch").checked;
      const useKneeFlex = document.getElementById("dof-knee-flex").checked;
      const useHip = document.getElementById("dof-hip").checked;
      const useTrunkFlex = document.getElementById("dof-trunk-flex").checked;
      const useTrunkTors = document.getElementById("dof-trunk-tors").checked;
      const showGhost = document.getElementById("toggle-ghost").checked;
      const showTriads = document.getElementById("toggle-triads").checked;
      const showGravity = document.getElementById("toggle-gravity").checked;
      const showSlope = document.getElementById("toggle-slope").checked;
      const showCourse = document.getElementById("toggle-course").checked;

      triadGroup.visible = showTriads;
      gravityGroup.visible = showGravity;
      if (pisteSlopeGroup) {
        pisteSlopeGroup.rotation.z = showSlope ? (-18 * (Math.PI / 180)) : 0;
      }

      // Math helpers
      const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
      const toRad = Math.PI / 180;

      // Telemetry values
      let edgingDeg = useEdging ? lerpVal(clip.edging_deg) : 0;
      let pitchDeg = usePitch ? lerpVal(clip.pitch_deg) : 0;
      let tiltDeg = lerpVal(clip.tilt_deg);
      let vComKmh = clip.v_com_kmh ? lerpVal(clip.v_com_kmh) : 0;
      let gLoad = clip.g_load ? lerpVal(clip.g_load) : 1.0;
      let slipDeg = clip.slip_deg ? lerpVal(clip.slip_deg) : 0.0;

      // Direct ISB Rotation Matrices + Seel Functional Knee Hinge (calibrated per-athlete static stance)
      let kneeLead = lerpVec3(clip.knee_lead);
      let trunk = lerpVec3(clip.trunk);
      let hipLead = lerpVec3(clip.hip_lead);
      let trunkBoard = clip.trunk_board ? lerpVec3(clip.trunk_board) : [0, 0, 0];

      if (!useKneeFlex) { kneeLead[0] = 0; }
      if (!useHip) { hipLead = [0, 0, 0]; }
      if (!useTrunkFlex) { trunk[0] = 0; trunk[1] = 0; }
      if (!useTrunkTors) { trunk[2] = 0; }

      const edgingRad = edgingDeg * toRad;
      const pitchRad = pitchDeg * toRad;

      const baseKneeDeg = (clip.static_knee_deg != null) ? clip.static_knee_deg : 22;
      const kneeFlexDeg = baseKneeDeg + kneeLead[0];
      const kneeFlexRad = clamp(kneeFlexDeg, -25, 115) * toRad;

      // ----------------------------------------------------------------------
      // 1. Rider Facing Sign, Board Roll (Edging) & Moving Slalom Trajectory
      // ----------------------------------------------------------------------
      // Regular: s = +1 (Lead foot Left at +X, faces +Z)
      // Goofy:   s = -1 (Lead foot Right at +X, faces -Z via 180° Y-yaw)
      const s = (clip.stance === "regular") ? 1 : -1;
      const baseYaw = (s === 1) ? 0 : Math.PI;

      const boardRoll = edgingRad;
      const edgeLiftY = (SEGS.boardWidth / 2) * Math.sin(Math.abs(boardRoll));

      let boardYaw = -0.35 * edgingRad;
      let riderZ = 0.0;

      if (showCourse && !clip.is_static && clip.x_piste && clip.z_piste) {
        const xCur = lerpVal(clip.x_piste);
        const zCur = lerpVal(clip.z_piste);
        const headingYaw = lerpVal(clip.heading_rad);

        courseGroup.visible = true;
        courseGroup.position.x = -xCur;
        if (meshRefs.staticGrid) meshRefs.staticGrid.visible = false;

        // Progressive carved groove trail up to current sample idx1
        if (meshRefs.carveLine1) meshRefs.carveLine1.geometry.setDrawRange(0, idx1 + 1);
        if (meshRefs.carveLine2) meshRefs.carveLine2.geometry.setDrawRange(0, idx1 + 1);

        boardYaw = headingYaw;
        riderZ = zCur;
        controls.target.z = 0.45 * zCur;
      } else {
        if (courseGroup) courseGroup.visible = false;
        if (meshRefs.staticGrid) meshRefs.staticGrid.visible = true;
        controls.target.z = 0;
      }

      // Position board on snow surface and along lateral slalom trajectory z(t)
      boardGroup.position.set(0, edgeLiftY, riderZ);
      if (edgeFlashGroup) {
        edgeFlashGroup.position.set(0, 0, riderZ);
      }

      // Unified board orientation: Steering yaw around Y, then lateral roll around X
      const qBoard = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(boardRoll, boardYaw, 0, "YXZ")
      );
      boardGroup.quaternion.copy(qBoard);

      const qBaseYaw = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), baseYaw);
      const qRiderBase = qBoard.clone().multiply(qBaseYaw);

      // Adjust highbacks on bindings to match rider facing
      if (meshRefs.highbacks) {
        meshRefs.highbacks.forEach(hb => {
          hb.position.z = -s * 0.05;
          hb.rotation.x = -s * 0.15;
        });
      }

      // ----------------------------------------------------------------------
      // 2. Ankles on the Tilted Board
      // ----------------------------------------------------------------------
      // Leading foot at +SEGS.stanceWidth / 2, Trailing foot at -SEGS.stanceWidth / 2
      const pAnkleLead = boardGroup.position.clone().add(
        new THREE.Vector3(+SEGS.stanceWidth / 2, SEGS.boardThick + 0.05, 0).applyQuaternion(qBoard)
      );
      const pAnkleTrail = boardGroup.position.clone().add(
        new THREE.Vector3(-SEGS.stanceWidth / 2, SEGS.boardThick + 0.05, 0).applyQuaternion(qBoard)
      );

      // Boots
      meshRefs.boot_lead.position.copy(pAnkleLead);
      meshRefs.boot_trail.position.copy(pAnkleTrail);

      const leadBindingAngle = (s === 1 ? 15 : -15) * toRad;
      const qBootLead = qRiderBase.clone().multiply(
        new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), leadBindingAngle)
      );
      meshRefs.boot_lead.quaternion.copy(qBootLead);
      meshRefs.boot_trail.quaternion.copy(qRiderBase);

      // ----------------------------------------------------------------------
      // 3. Leading Shank (pAnkleLead -> pKneeLead)
      // ----------------------------------------------------------------------
      // Board-relative directions
      const upBoard = new THREE.Vector3(0, 1, 0).applyQuaternion(qBoard);
      const toeDir = new THREE.Vector3(0, 0, s).applyQuaternion(qBoard);
      const noseDir = new THREE.Vector3(1, 0, 0).applyQuaternion(qBoard);

      // Ankle dorsiflexion in stiff snowboard boot (anchored on athlete's static boot forward lean)
      const baseAnkleRad = ((clip.static_ankle_deg != null) ? clip.static_ankle_deg : 16) * toRad;
      const ankleDorsi = clamp(
        baseAnkleRad + 0.18 * (Math.sin(kneeFlexRad) - Math.sin(baseKneeDeg * toRad)),
        0.14,
        0.56
      );
      const shankPitchAngle = clamp(-0.3 * pitchRad, -15 * toRad, 15 * toRad);

      const deltaKnee = upBoard.clone().multiplyScalar(SEGS.shankLen * Math.cos(ankleDorsi) * Math.cos(shankPitchAngle))
        .add(toeDir.clone().multiplyScalar(SEGS.shankLen * Math.sin(ankleDorsi)))
        .add(noseDir.clone().multiplyScalar(SEGS.shankLen * Math.sin(shankPitchAngle)));
      const pKneeLead = pAnkleLead.clone().add(deltaKnee);

      positionSegment(meshRefs.shank_lead, pAnkleLead, pKneeLead);
      meshRefs.knee_lead.position.copy(pKneeLead);

      // Triad on leading shank
      meshRefs.leadKneeTriad.position.copy(pKneeLead);
      meshRefs.leadKneeTriad.quaternion.copy(meshRefs.shank_lead.quaternion);

      // ----------------------------------------------------------------------
      // 4. Leading Thigh (pKneeLead -> pHipLead)
      // ----------------------------------------------------------------------
      // Thigh folds BACKWARD toward heels (-toeDir) by kneeFlexRad relative to shank
      const thighTilt = ankleDorsi - kneeFlexRad;
      const thighXAngle = -Math.asin(clamp((SEGS.stanceWidth - SEGS.pelvisWidth) / (2 * SEGS.thighLen), -0.5, 0.5));

      const deltaHip = upBoard.clone().multiplyScalar(SEGS.thighLen * Math.cos(thighTilt) * Math.cos(thighXAngle))
        .add(toeDir.clone().multiplyScalar(SEGS.thighLen * Math.sin(thighTilt)))
        .add(noseDir.clone().multiplyScalar(SEGS.thighLen * Math.sin(thighXAngle)));
      const pHipLead = pKneeLead.clone().add(deltaHip);

      positionSegment(meshRefs.thigh_lead, pKneeLead, pHipLead);

      // ----------------------------------------------------------------------
      // 5. Pelvis (pPelvis) & Trailing Hip (pHipTrail)
      // ----------------------------------------------------------------------
      // Leading hip at +SEGS.pelvisWidth / 2 (Nose +X), Trailing hip at -SEGS.pelvisWidth / 2 (Tail -X)
      const hipOffsetVec = new THREE.Vector3(SEGS.pelvisWidth / 2, 0, 0).applyQuaternion(qBoard);
      const pPelvis = pHipLead.clone().sub(hipOffsetVec);
      const pHipTrail = pPelvis.clone().sub(hipOffsetVec);

      // Pelvis orientation from closed-chain thigh tilt + measured hip flexion kinematics
      const hipFlexDeg = clamp(hipLead[0], -20, 110);
      const hipLatDeg = clamp(hipLead[1], -25, 25);
      const hipRotDeg = clamp(hipLead[2], -35, 35);
      const pelvisPitchRad = useHip
        ? clamp(thighTilt + hipFlexDeg * toRad, -10 * toRad, 78 * toRad)
        : 0;

      const qPelvisRel = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(
          pelvisPitchRad,
          (-0.4 * hipRotDeg) * toRad,
          (-0.4 * hipLatDeg) * toRad,
          "XZY"
        )
      );
      const qPelvis = qRiderBase.clone().multiply(qPelvisRel);

      meshRefs.pelvis.position.copy(pPelvis);
      meshRefs.pelvis.quaternion.copy(qPelvis);
      meshRefs.pelvisTriad.position.copy(pPelvis);
      meshRefs.pelvisTriad.quaternion.copy(qPelvis);

      // ----------------------------------------------------------------------
      // 6. Trunk, Neck & Head (qTrunk)
      // ----------------------------------------------------------------------
      const trunkFlexDeg = clamp(trunk[0], -25, 45);
      const trunkLatDeg = clamp(trunk[1], -50, 50);
      const trunkTorsDeg = clamp(trunk[2], -65, 65);

      const qTrunkRel = new THREE.Quaternion().setFromEuler(
        new THREE.Euler(
          trunkFlexDeg * toRad,
          trunkTorsDeg * toRad,
          trunkLatDeg * toRad,
          "XZY"
        )
      );
      const qTrunk = qPelvis.clone().multiply(qTrunkRel);

      meshRefs.spine.position.copy(pPelvis);
      meshRefs.spine.quaternion.copy(qTrunk);

      const pShoulder = pPelvis.clone().add(new THREE.Vector3(0, SEGS.spineLen, 0).applyQuaternion(qTrunk));
      meshRefs.trunkTriad.position.copy(pShoulder);
      meshRefs.trunkTriad.quaternion.copy(qTrunk);

      // ----------------------------------------------------------------------
      // 7. Trailing Leg (Ghost 2-link IK between pHipTrail and pAnkleTrail)
      // ----------------------------------------------------------------------
      const showTrailing = showGhost;
      meshRefs.thigh_trail.visible = showTrailing;
      meshRefs.knee_trail.visible = showTrailing;
      meshRefs.shank_trail.visible = showTrailing;
      meshRefs.boot_trail.visible = showTrailing;

      if (showTrailing) {
        const l1 = SEGS.thighLen;
        const l2 = SEGS.shankLen;
        const hipToAnkle = new THREE.Vector3().subVectors(pAnkleTrail, pHipTrail);
        // Soft clamping: max reach bounded to 96% of total leg length to eliminate extension popping
        const maxDist = 0.96 * (l1 + l2);
        const dist = Math.min(hipToAnkle.length(), maxDist);

        // Clamp cosAngle to [-0.99, 0.965] so knee maintains at least ~15.2° athletic flex and never locks at 0° (full extension)
        const cosAngle = clamp((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -0.99, 0.965);
        const angle = Math.acos(cosAngle);

        // Knee bend direction in rider toe direction
        const bendDir = toeDir.clone();
        const alongDir = hipToAnkle.clone().normalize();
        const bendPerp = bendDir.clone().sub(alongDir.clone().multiplyScalar(bendDir.dot(alongDir))).normalize();

        const kneeOffset = bendPerp.multiplyScalar(l1 * Math.sin(angle));
        const pKneeTrail = pHipTrail.clone().add(alongDir.clone().multiplyScalar(l1 * Math.cos(angle))).add(kneeOffset);

        positionSegment(meshRefs.thigh_trail, pHipTrail, pKneeTrail);
        meshRefs.knee_trail.position.copy(pKneeTrail);
        positionSegment(meshRefs.shank_trail, pKneeTrail, pAnkleTrail);
      }

      // ----------------------------------------------------------------------
      // 8. Turn Events (Gates Gk and Edge Changes Ek)
      // ----------------------------------------------------------------------
      updateTurnEvents(t, edgingDeg, s, showCourse && !clip.is_static);

      // Update Live Telemetry Card
      updateTelemetryCard(t, edgingDeg, pitchDeg, tiltDeg, [kneeFlexDeg, kneeLead[1], kneeLead[2]], hipLead, trunk, trunkBoard, vComKmh, gLoad, slipDeg);
    }

    // Handles Gate Apex Gk and Edge Change Ek visual indicators
    function updateTurnEvents(t, edgingDeg, s = 1, showCourse = false) {
      if (clip.is_static) {
        document.getElementById("banner-turn-label").textContent = "STATIC STANCE — 0.0° Reference";
        document.getElementById("banner-toast").style.display = "none";
        meshRefs.gatePole.visible = false;
        meshRefs.edgeRingMat.opacity = 0.0;
        return;
      }

      // Check active turn
      let currentTurn = null;
      if (clip.turns) {
        for (let i = 0; i < clip.turns.length; i++) {
          const tn = clip.turns[i];
          if (t >= tn.start_t && t <= tn.end_t) {
            currentTurn = tn;
            break;
          }
        }
      }

      let bannerText = "";
      if (currentTurn) {
        const isT1 = t <= currentTurn.gate_t;
        const phaseName = isT1 ? "Phase T1 (Entry)" : "Phase T2 (Exit)";
        const typeClass = currentTurn.type === "frontside" ? "phase-frontside" : "phase-backside";
        const typeName = currentTurn.type === "frontside" ? "Frontside (Toeside)" : "Backside (Heelside)";
        bannerText = `TURN ${currentTurn.index} <span class="phase-pill ${typeClass}">${typeName}</span> — ${phaseName}`;
      } else {
        bannerText = "SLALOM CARVING — World Cup Telemetry";
      }
      document.getElementById("banner-turn-label").innerHTML = bannerText;

      // Gate crossing event (within +-0.15s of Gk)
      let nearGate = null;
      if (clip.gates) {
        for (let i = 0; i < clip.gates.length; i++) {
          if (Math.abs(t - clip.gates[i].t) < 0.16) {
            nearGate = clip.gates[i];
            break;
          }
        }
      }

      // Edge change event (within +-0.12s of Ek)
      let nearEdge = null;
      if (clip.edges) {
        for (let i = 0; i < clip.edges.length; i++) {
          if (Math.abs(t - clip.edges[i].t) < 0.14) {
            nearEdge = clip.edges[i];
            break;
          }
        }
      }

      const toast = document.getElementById("banner-toast");
      if (nearGate) {
        toast.style.display = "inline-block";
        toast.style.borderColor = "rgba(63, 185, 80, 0.8)";
        toast.style.color = "#3fb950";
        toast.innerHTML = `🏁 GATE PASSAGE ${nearGate.label} (Turn Apex)`;
        meshRefs.gatePole.visible = !showCourse;
        meshRefs.gatePoleMat.emissive.setHex(0x3fb950);

        // Position fallback pole on inside of turn when course is hidden
        const isFrontside = currentTurn ? currentTurn.type === "frontside" : (edgingDeg > 0);
        const poleZ = isFrontside ? (s * 0.85) : (-s * 0.85);
        meshRefs.gatePole.position.set(0.4, 0, poleZ);
      } else if (nearEdge) {
        toast.style.display = "inline-block";
        toast.style.borderColor = "rgba(0, 210, 255, 0.8)";
        toast.style.color = "#00d2ff";
        toast.innerHTML = `⚡ EDGE SWITCH ${nearEdge.label}`;
        meshRefs.gatePole.visible = false;
        meshRefs.edgeRingMat.opacity = 0.85;
      } else {
        toast.style.display = "none";
        meshRefs.gatePole.visible = false;
        meshRefs.edgeRingMat.opacity = 0.0;
      }
    }

    // Telemetry Card Values
    function updateTelemetryCard(t, edging, pitch, tilt, knee, hip, trunk, tb, vComKmh = 0, gLoad = 1.0, slipDeg = 0.0) {
      document.getElementById("telem-ath-stance").textContent = `${clip.athlete_id} (${clip.stance.toUpperCase()})`;

      const solverEl = document.getElementById("telem-solver");
      if (solverEl) {
        solverEl.textContent = "ISB + Seel Functional Hinge";
        solverEl.style.color = "var(--accent-green)";
      }

      let phaseStr = "-";
      if (clip.is_static) {
        phaseStr = "Static (0°)";
      } else if (clip.turns) {
        for (let i = 0; i < clip.turns.length; i++) {
          const tn = clip.turns[i];
          if (t >= tn.start_t && t <= tn.end_t) {
            phaseStr = `Turn G${tn.index} (${tn.type})`;
            break;
          }
        }
      }
      document.getElementById("telem-phase").textContent = phaseStr;

      const vcomEl = document.getElementById("telem-vcom");
      if (vcomEl) {
        vcomEl.textContent = clip.is_static ? "0.0 km/h (0.0 m/s)" : `${vComKmh.toFixed(1)} km/h (${(vComKmh / 3.6).toFixed(1)} m/s)`;
      }
      const gloadEl = document.getElementById("telem-gload");
      if (gloadEl) {
        gloadEl.textContent = `${gLoad.toFixed(2)} G`;
      }
      const slipEl = document.getElementById("telem-slip");
      if (slipEl) {
        slipEl.textContent = clip.is_static ? "0.0°" : `${slipDeg >= 0 ? "+" : ""}${slipDeg.toFixed(1)}°`;
      }

      document.getElementById("telem-edging").textContent = `${edging >= 0 ? "+" : ""}${edging.toFixed(2)}°`;
      document.getElementById("telem-pitch").textContent = `${pitch >= 0 ? "+" : ""}${pitch.toFixed(2)}°`;
      document.getElementById("telem-tilt").textContent = `${tilt.toFixed(2)}°`;
      document.getElementById("telem-knee").textContent = `[${knee[0].toFixed(2)}°, ${knee[1].toFixed(2)}°, ${knee[2].toFixed(2)}°]`;
      document.getElementById("telem-hip").textContent = `[${hip[0].toFixed(2)}°, ${hip[1].toFixed(2)}°, ${hip[2].toFixed(2)}°]`;
      document.getElementById("telem-trunk").textContent = `[${trunk[0].toFixed(2)}°, ${trunk[1].toFixed(2)}°, ${trunk[2].toFixed(2)}°]`;
      if (tb) {
        document.getElementById("telem-trunk-board").textContent = `[${tb[0].toFixed(2)}°, ${tb[1].toFixed(2)}°, ${tb[2].toFixed(2)}°]`;
      }
    }

    // 2D Synchronized Canvas Chart
    function render2DChart() {
      const canvas = document.getElementById("chart-canvas");
      const ctx = canvas.getContext("2d");
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      ctx.scale(dpr, dpr);

      ctx.clearRect(0, 0, w, h);

      if (!clip || !clip.t.length) return;
      const n = clip.t.length;
      const tMax = clip.duration || 1.0;

      // Axis bounds: angle range [-75°, +85°]
      const yMin = -75, yMax = 85;
      const toY = (val) => h - ((val - yMin) / (yMax - yMin)) * h;
      const toX = (timeVal) => (timeVal / tMax) * w;

      // Shaded Turn Bands (T1 / T2)
      if (clip.turns) {
        clip.turns.forEach(tn => {
          const xStart = toX(tn.start_t);
          const xGate = toX(tn.gate_t);
          const xEnd = toX(tn.end_t);

          // T1 Entry
          ctx.fillStyle = "rgba(56, 139, 253, 0.08)";
          ctx.fillRect(xStart, 0, Math.max(0, xGate - xStart), h);

          // T2 Exit
          ctx.fillStyle = "rgba(248, 81, 73, 0.06)";
          ctx.fillRect(xGate, 0, Math.max(0, xEnd - xGate), h);
        });
      }

      // Zero reference line
      ctx.strokeStyle = "rgba(139, 148, 158, 0.25)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(0, toY(0));
      ctx.lineTo(w, toY(0));
      ctx.stroke();
      ctx.setLineDash([]);

      // Vertical Gate lines (Gk)
      if (clip.gates) {
        clip.gates.forEach(g => {
          const gx = toX(g.t);
          ctx.strokeStyle = "rgba(63, 185, 80, 0.55)";
          ctx.lineWidth = 1.2;
          ctx.setLineDash([2, 4]);
          ctx.beginPath();
          ctx.moveTo(gx, 0);
          ctx.lineTo(gx, h);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = "#3fb950";
          ctx.font = "9px sans-serif";
          ctx.fillText(g.label, gx + 2, 11);
        });
      }

      // Vertical Edge Change lines (Ek)
      if (clip.edges) {
        clip.edges.forEach(e => {
          const ex = toX(e.t);
          ctx.strokeStyle = "rgba(0, 210, 255, 0.4)";
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(ex, 0);
          ctx.lineTo(ex, h);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = "#00d2ff";
          ctx.font = "8px sans-serif";
          ctx.fillText(e.label, ex + 2, h - 3);
        });
      }

      // Helper to plot curve
      function plotLine(data, color, width = 1.5, dashed = false) {
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        if (dashed) ctx.setLineDash([4, 3]);
        else ctx.setLineDash([]);
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const x = toX(clip.t[i]);
          const y = toY(data[i]);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // 1. Edging Roll (Blue)
      plotLine(clip.edging_deg, "#388bfd", 1.8);

      // 2. Tibia Pitch (Amber)
      plotLine(clip.pitch_deg, "#d29922", 1.4);

      // 3. Leading Knee Flexion (Solid Bright Green)
      const baseKneeDeg = (clip.static_knee_deg != null) ? clip.static_knee_deg : 22;
      const kneeFlex = clip.knee_lead.map(v => baseKneeDeg + v[0]);
      plotLine(kneeFlex, "#3fb950", 2.2, false);

      // 4. Trunk Axial Torsion rel Pelvis (Purple)
      const trunkTors = clip.trunk.map(v => v[2]);
      plotLine(trunkTors, "#a371f7", 1.2);

      // 5. Trunk Axial Torsion rel Board (Orange - Anticipo/Controrotazione)
      if (clip.trunk_board) {
        const tbTors = clip.trunk_board.map(v => v[2]);
        plotLine(tbTors, "#f0883e", 1.5);
      }

      // Scrubber Cursor
      const curX = toX(currentTime);
      ctx.strokeStyle = "#e3b341";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(curX, 0);
      ctx.lineTo(curX, h);
      ctx.stroke();

      ctx.fillStyle = "#e3b341";
      ctx.beginPath();
      ctx.arc(curX, h / 2, 4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Switch clip
    function switchClip(clipId) {
      if (!CLIPS[clipId]) return;
      currentClipId = clipId;
      clip = CLIPS[clipId];
      currentAthleteId = clip.athlete_id;
      currentTrialType = clip.trial_type;
      currentTime = 0.0;
      rebuildRigForClip(clip);

      // Synchronize dropdown selectors
      if (athSelect.value !== currentAthleteId) {
        athSelect.value = currentAthleteId;
      }
      populateTrialDropdown(currentAthleteId, currentTrialType);
      if (trialSelect.value !== currentTrialType) {
        trialSelect.value = currentTrialType;
      }

      // Reset slider thumb and readout
      const slider = document.getElementById("timeline-slider");
      slider.value = 0;
      document.getElementById("time-readout").textContent = `0.00 / ${clip.duration.toFixed(2)} s`;

      // Adjust camera focus (stance-aware so Goofy riders face the camera cleanly)
      const camS = (clip && clip.stance === "goofy") ? -1 : 1;
      if (clip.is_static) {
        controls.target.set(0, 0.85, 0);
        camera.position.set(2.4, 1.8, 2.8 * camS);
      } else {
        controls.target.set(0, 0.85, 0);
        camera.position.set(3.2, 2.3, 3.6 * camS);
      }
      controls.update();

      rebuildSlalomCourse(clip);
      render2DChart();
      updateMannequinPose(currentTime);
    }

    // Animation Loop
    function animate(timestamp) {
      requestAnimationFrame(animate);

      if (lastAnimTimestamp === null) lastAnimTimestamp = timestamp;
      const deltaSec = (timestamp - lastAnimTimestamp) / 1000;
      lastAnimTimestamp = timestamp;

      if (isPlaying && clip && clip.duration > 0) {
        currentTime += deltaSec * playSpeed;
        if (currentTime > clip.duration) {
          currentTime = 0.0; // Loop
        }
        const slider = document.getElementById("timeline-slider");
        slider.value = (currentTime / clip.duration) * 1000;
        document.getElementById("time-readout").textContent = `${currentTime.toFixed(2)} / ${clip.duration.toFixed(2)} s`;
        render2DChart();
      }

      updateMannequinPose(currentTime);
      controls.update();
      renderer.render(scene, camera);
    }

    // Playback Event Handlers
    const playBtn = document.getElementById("play-pause-btn");
    playBtn.addEventListener("click", () => {
      isPlaying = !isPlaying;
      playBtn.textContent = isPlaying ? "⏸" : "▶";
    });

    window.addEventListener("keydown", (e) => {
      if (e.code === "Space") {
        e.preventDefault();
        playBtn.click();
      } else if (e.code === "ArrowRight") {
        currentTime = Math.min(clip.duration, currentTime + 0.1);
        const slider = document.getElementById("timeline-slider");
        slider.value = (currentTime / clip.duration) * 1000;
        document.getElementById("time-readout").textContent = `${currentTime.toFixed(2)} / ${clip.duration.toFixed(2)} s`;
        updateMannequinPose(currentTime);
        render2DChart();
      } else if (e.code === "ArrowLeft") {
        currentTime = Math.max(0, currentTime - 0.1);
        const slider = document.getElementById("timeline-slider");
        slider.value = (currentTime / clip.duration) * 1000;
        document.getElementById("time-readout").textContent = `${currentTime.toFixed(2)} / ${clip.duration.toFixed(2)} s`;
        updateMannequinPose(currentTime);
        render2DChart();
      }
    });

    const slider = document.getElementById("timeline-slider");
    slider.addEventListener("input", (e) => {
      if (clip && clip.duration > 0) {
        currentTime = (parseFloat(e.target.value) / 1000) * clip.duration;
        document.getElementById("time-readout").textContent = `${currentTime.toFixed(2)} / ${clip.duration.toFixed(2)} s`;
        updateMannequinPose(currentTime);
        render2DChart();
      }
    });

    // Chart timeline scrubbing
    const chartWrap = document.getElementById("chart-wrap");
    function scrubFromMouse(e) {
      const rect = chartWrap.getBoundingClientRect();
      const clickX = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
      const fraction = clickX / rect.width;
      if (clip && clip.duration > 0) {
        currentTime = fraction * clip.duration;
        slider.value = fraction * 1000;
        document.getElementById("time-readout").textContent = `${currentTime.toFixed(2)} / ${clip.duration.toFixed(2)} s`;
        updateMannequinPose(currentTime);
        render2DChart();
      }
    }
    let isScrubbing = false;
    chartWrap.addEventListener("mousedown", (e) => { isScrubbing = true; scrubFromMouse(e); });
    window.addEventListener("mousemove", (e) => { if (isScrubbing) scrubFromMouse(e); });
    window.addEventListener("mouseup", () => { isScrubbing = false; });

    function setPlaySpeed(speed) {
      playSpeed = speed;
      document.querySelectorAll(".speed-btn").forEach(btn => {
        btn.classList.toggle("active", parseFloat(btn.textContent) === speed);
      });
    }

    function setCameraView(view) {
      const camS = (clip && clip.stance === "goofy") ? -1 : 1;
      if (view === "orbit") {
        camera.position.set(3.0, 2.2, 3.2 * camS);
        controls.target.set(0, 0.85, 0);
      } else if (view === "front") {
        camera.position.set(0, 1.2, 3.8 * camS);
        controls.target.set(0, 0.85, 0);
      } else if (view === "side") {
        camera.position.set(3.8, 1.1, 0);
        controls.target.set(0, 0.85, 0);
      } else if (view === "top") {
        camera.position.set(0, 4.6, 0.01 * camS);
        controls.target.set(0, 0, 0);
      }
      controls.update();
    }

    function onWindowResize() {
      const container = document.getElementById("viewport-container");
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
      render2DChart();
    }

    // Instant update on toggle checkbox change even when paused
    document.querySelectorAll("#dof-panel input[type='checkbox']").forEach(cb => {
      cb.addEventListener("change", () => {
        if (!isPlaying) {
          updateMannequinPose(currentTime);
          render2DChart();
        }
      });
    });

    // Launch Visualizer
    initScene();
    switchClip(currentClipId);
    requestAnimationFrame(animate);
  </script>
</body>
</html>
"""


def generate_visualizer_html(clips_data: dict) -> str:
    """Builds the complete self-contained Three.js 3D Mannequin Visualizer HTML."""
    clips_json = json.dumps(clips_data, indent=None)
    html = HTML_TEMPLATE.replace("__CLIPS_DATA_JSON__", clips_json)
    vendor_dir = PROJECT_ROOT / "scripts" / "vendor"
    three_js = vendor_dir / "three.min.js"
    orbit_js = vendor_dir / "OrbitControls.js"
    if three_js.exists() and orbit_js.exists():
        html = html.replace(
            '<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>',
            f"<script>{three_js.read_text(encoding='utf-8')}</script>",
        )
        html = html.replace(
            '<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>',
            f"<script>{orbit_js.read_text(encoding='utf-8')}</script>",
        )
    return html


def main():
    parser = argparse.ArgumentParser(description="Build standalone Three.js 3D snowboard mannequin HTML viewer.")
    parser.add_argument(
        "--public-demo",
        action="store_true",
        help="Export only 2 anonymized runs (1 Pro, 1 Amateur) with nominal anthropometry to docs/assets/mannequin_demo_3d.html",
    )
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / "data"
    if args.public_demo:
        print(f"Extracting anonymized 2-clip public demo from {data_dir}...")
        clips = extract_public_demo_clips(data_dir)
        dests = [PUBLIC_DEMO_DEST]
    else:
        print(f"Extracting telemetry clips across all 6 OPAL athletes from {data_dir}...")
        clips = extract_all_clips(data_dir)
        dests = DEST_PATHS

    print(f"\nExtracted {len(clips)} total clips:")
    for cid, c in sorted(clips.items()):
        g_count = len(c.get("gates", []))
        e_count = len(c.get("edges", []))
        print(f"  [{c['athlete_id']}] {c['trial_type']:<10} | {c['duration']:4.1f}s | {c['n_samples']:3d} pts | gates: {g_count} | edges: {e_count}")

    print("\nGenerating standalone Three.js HTML visualizer...")
    html_content = generate_visualizer_html(clips)
    print(f"Generated HTML size: {len(html_content) / 1024:.1f} KB")

    for dest in dests:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(html_content, encoding="utf-8")
        print(f"Saved visualizer to: {dest}")


if __name__ == "__main__":
    main()
