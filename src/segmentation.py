"""Turn segmentation and 4-phase timing module for alpine snowboarding telemetry.

Implements the coupled roll + accelerometer segmentation algorithm and dual-band
PCA kinematics for alpine snowboarding:
1. Extracts the 13 strictly alternating edge switches (E_1 .. E_13) from the leading
   shank's quaternion board-edging roll rate (filtered at 1.0 Hz, aligned in polarity
   with omega_y), falling back directly to 1.0 Hz omega_y when 3D quaternions are absent.
2. Within each edge-to-edge interval [E_k, E_{k+1}], locates the corresponding gate
   passage (G_k, 12 gates total) as the coupled local extremum of the leading shank's
   mediolateral acceleration (a_z, filtered at 1.0 Hz).
3. Decomposes each turn into its entry phase T1 (Edge_k -> Gate_k) and exit phase T2
   (Gate_k -> Edge_{k+1}), yielding the 4 temporal phases: T1Back, T2Back, T1Front, T2Front.
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from src.models import TrialData
from src.filter import butterworth_lowpass


@dataclass
class TurnSegment:
    """Represents a single segmented snowboard turn bounded by two consecutive edge switches
    and split by its intermediate gate passage into entry (T1) and exit (T2) phases.

    Attributes:
        turn_index: Progressive 1-based index of the official race turn (1..12).
        start_sample: Sample index of the entry edge switch (E_k).
        gate_sample: Sample index of the intermediate gate passage (G_k) on shank acc_z.
        end_sample: Sample index of the exit edge switch (E_{k+1}).
        start_time: Timestamp of the entry edge switch (E_k) in seconds.
        gate_time: Timestamp of the intermediate gate passage (G_k) in seconds.
        end_time: Timestamp of the exit edge switch (E_{k+1}) in seconds.
        turn_type: Classification of the turn ('backside' or 'frontside').
        t1_entry: Entry phase duration from E_k to G_k in seconds (T1Back or T1Front).
        t2_exit: Exit phase duration from G_k to E_{k+1} in seconds (T2Back or T2Front).
        duration: Total turn duration in seconds (t1_entry + t2_exit).
        peak_roll_rate: Peak roll angular velocity magnitude at entry edge switch [rad/s].
        peak_acc_z: Peak mediolateral acceleration at gate passage [m/s^2].
    """

    turn_index: int
    start_sample: int
    gate_sample: int
    end_sample: int
    start_time: float
    gate_time: float
    end_time: float
    turn_type: str
    t1_entry: float
    t2_exit: float
    duration: float
    peak_roll_rate: float
    peak_acc_z: float


def detect_turns_and_gates(
    trial: TrialData,
    stance: str,
    cutoff_hz: float = 1.0,
    filter_order: int = 4,
    min_edge_distance_s: float = 0.85,
    peak_prominence: float = 0.6,
    peak_height: float = 0.5,
    expected_edges: int = 13,
) -> Tuple[List[TurnSegment], np.ndarray, np.ndarray]:
    """Detects the 13 official edge switches and 12 coupled gate passages from leading shank IMU data.

    Follows the thesis methodology:
    - Leading shank (`shank_l` for regular, `shank_r` for goofy) is low-pass filtered at 1.0 Hz.
    - Edge switches (13 points) are strictly alternating maxima and minima of `gyr_y` (omega_y).
    - Gate passages (12 points) are the coupled local extrema of `acc_z` strictly bounded
      between consecutive edge switches [E_k, E_{k+1}].

    Args:
        trial: TrialData object containing synchronized IMU readings.
        stance: Athlete snowboard stance ('regular' -> left shank, 'goofy' -> right shank).
        cutoff_hz: Butterworth low-pass filter cutoff frequency in Hz (default: 1.0 Hz).
        filter_order: Filter order for zero-phase Butterworth filtering (default: 4).
        min_edge_distance_s: Minimum time separation between consecutive peaks of the same sign [s].
        peak_prominence: Minimum peak prominence for find_peaks on omega_y [rad/s].
        peak_height: Minimum absolute peak height for find_peaks on omega_y [rad/s].
        expected_edges: Number of official edge switches in the course (default: 13 -> 12 turns).

    Returns:
        Tuple containing:
        - turns: List of 12 TurnSegment objects with T1/T2 phase decomposition.
        - edge_indices: 1D numpy array of the 13 sample indices for edge switches.
        - gate_indices: 1D numpy array of the 12 sample indices for gate passages.
    """
    stance_lower = stance.lower()
    leading_shank = "shank_l" if stance_lower == "regular" else "shank_r"

    if leading_shank not in trial.sensors:
        raise KeyError(
            f"Leading shank '{leading_shank}' for stance '{stance}' not found in trial '{trial.trial_name}'."
        )

    sens = trial.sensors[leading_shank]
    fs = sens.fs
    time = sens.time
    min_dist_samples = int(min_edge_distance_s * fs)

    # 1. Zero-phase 4th-order Butterworth low-pass filtering at 1.0 Hz
    # When 3D quaternions are available, use the PCA-calibrated board edging roll rate
    # (invariant to binding stance angle beta_binding, fixing Goofy asymmetry on atleta_02);
    # otherwise fall back to raw shank gyr_y (e.g., synthetic tests without quaternions).
    gyr_y_filt = butterworth_lowpass(sens.gyr[:, 1], cutoff_hz=cutoff_hz, fs=fs, order=filter_order)
    if sens.quat is not None and float(np.max(np.std(sens.quat, axis=0))) > 1e-3:
        from src.kinematics import align_sensor_to_anatomical, compute_gravity_tilt

        q_anat = align_sensor_to_anatomical(sens.quat, leading_shank)
        _, roll_deg = compute_gravity_tilt(q_anat, q_static_mean=q_anat[0], is_anatomical=True)
        roll_lp = butterworth_lowpass(roll_deg - np.median(roll_deg), cutoff_hz=cutoff_hz, fs=fs, order=filter_order)
        wy_filt = np.gradient(np.deg2rad(roll_lp), 1.0 / fs)
        # Preserve thesis sign convention (positive/negative matches shank gyr_y)
        if float(np.std(gyr_y_filt)) > 1e-4 and float(np.corrcoef(wy_filt, gyr_y_filt)[0, 1]) < 0.0:
            wy_filt = -wy_filt
    else:
        roll_lp = None
        wy_filt = gyr_y_filt
    az_filt = butterworth_lowpass(sens.acc[:, 2], cutoff_hz=cutoff_hz, fs=fs, order=filter_order)

    # 2. Find candidate positive and negative peaks on roll rate
    pos_pks, _ = find_peaks(wy_filt, distance=min_dist_samples, prominence=peak_prominence, height=peak_height)
    neg_pks, _ = find_peaks(-wy_filt, distance=min_dist_samples, prominence=peak_prominence, height=peak_height)

    events = [(int(idx), 1, float(abs(wy_filt[idx]))) for idx in pos_pks] + [
        (int(idx), -1, float(abs(wy_filt[idx]))) for idx in neg_pks
    ]
    events.sort(key=lambda x: x[0])

    # 3. Enforce strict sign alternation (+ / - / + / -) and minimum physical turn duration
    # If two consecutive detections share the same sign OR are closer than 0.80s (amateur double-wobble),
    # retain the dominant peak with higher angular velocity magnitude.
    min_opp_samples = int(0.80 * fs)
    alternating_events = []
    for ev in events:
        if not alternating_events:
            alternating_events.append(ev)
        elif alternating_events[-1][1] == ev[1]:
            if ev[2] > alternating_events[-1][2]:
                alternating_events[-1] = ev
        elif (ev[0] - alternating_events[-1][0]) < min_opp_samples:
            if ev[2] > alternating_events[-1][2]:
                alternating_events[-1] = ev
        else:
            alternating_events.append(ev)

    # 4. Select the official race sequence of `expected_edges` (13 edges -> 12 gates)
    # In Val Senales protocol, Turn 1 is Backside for Regular (starts at positive omega_y peak)
    # and Frontside for Goofy (starts at negative omega_y peak).
    target_first_sign = 1 if stance_lower == "regular" else -1
    n_target = min(expected_edges, len(alternating_events))

    best_seq = None
    best_score = -1.0

    for s in range(len(alternating_events) - n_target + 1):
        if alternating_events[s][1] != target_first_sign:
            continue
        sub = alternating_events[s : s + n_target]
        dts = [(sub[k + 1][0] - sub[k][0]) / fs for k in range(len(sub) - 1)]
        if dts and max(dts) > 5.0:
            continue
        score = sum(x[2] for x in sub)
        if score > best_score:
            best_score = score
            best_seq = [x[0] for x in sub]

    if best_seq is None:
        best_seq = [x[0] for x in alternating_events[:n_target]]

    edge_indices = np.array(best_seq, dtype=int)

    # 5. Coupled Gate Detection on shank mediolateral acceleration (acc_z) inside [E_k, E_{k+1}]
    gate_indices_list = []
    turns: List[TurnSegment] = []

    for k in range(len(edge_indices) - 1):
        e1 = int(edge_indices[k])
        e2 = int(edge_indices[k + 1])
        sub_az = az_filt[e1 : e2 + 1]
        margin = max(1, int(0.25 * len(sub_az)))

        # When entry omega_y > 0, mediolateral acceleration az reaches a local minimum at gate crossing;
        # when entry omega_y < 0, az reaches a local maximum at gate crossing.
        # Restrict candidate peaks to interior [25%, 75%] to reject boundary bumps and prevent gate bunching.
        if wy_filt[e1] > 0:
            pks, _ = find_peaks(-sub_az)
            pks = [p for p in pks if margin <= p <= len(sub_az) - 1 - margin]
            if len(pks) > 0:
                g_idx = e1 + int(pks[int(np.argmax(-sub_az[pks]))])
            elif roll_lp is not None:
                g_idx = e1 + int(np.argmax(np.abs(roll_lp[e1 : e2 + 1])))
            else:
                g_idx = e1 + margin + int(np.argmin(sub_az[margin : len(sub_az) - margin]))
        else:
            pks, _ = find_peaks(sub_az)
            pks = [p for p in pks if margin <= p <= len(sub_az) - 1 - margin]
            if len(pks) > 0:
                g_idx = e1 + int(pks[int(np.argmax(sub_az[pks]))])
            elif roll_lp is not None:
                g_idx = e1 + int(np.argmax(np.abs(roll_lp[e1 : e2 + 1])))
            else:
                g_idx = e1 + margin + int(np.argmax(sub_az[margin : len(sub_az) - margin]))

        gate_indices_list.append(g_idx)

        # Turn type according to thesis convention (quattrotempi.m / trials_index.csv):
        # Regular starts with Backside on Turn 1 (k=0), alternating with Frontside.
        # Goofy starts with Frontside on Turn 1 (k=0), alternating with Backside.
        if stance_lower == "regular":
            turn_type = "backside" if (k % 2 == 0) else "frontside"
        else:
            turn_type = "frontside" if (k % 2 == 0) else "backside"

        t_start = float(time[e1])
        t_gate = float(time[g_idx])
        t_end = float(time[e2])
        t1_entry = t_gate - t_start
        t2_exit = t_end - t_gate

        turns.append(
            TurnSegment(
                turn_index=k + 1,
                start_sample=e1,
                gate_sample=g_idx,
                end_sample=e2,
                start_time=round(t_start, 3),
                gate_time=round(t_gate, 3),
                end_time=round(t_end, 3),
                turn_type=turn_type,
                t1_entry=round(t1_entry, 3),
                t2_exit=round(t2_exit, 3),
                duration=round(t_end - t_start, 3),
                peak_roll_rate=round(float(wy_filt[e1]), 3),
                peak_acc_z=round(float(az_filt[g_idx]), 3),
            )
        )

    gate_indices = np.array(gate_indices_list, dtype=int)
    return turns, edge_indices, gate_indices


def detect_turns(
    trial: TrialData,
    stance: str,
    cutoff_hz: float = 1.0,
    filter_order: int = 4,
) -> List[TurnSegment]:
    """Convenience wrapper returning the list of 12 TurnSegment objects."""
    turns, _, _ = detect_turns_and_gates(
        trial=trial, stance=stance, cutoff_hz=cutoff_hz, filter_order=filter_order
    )
    return turns


def turns_to_dataframe(turns: List[TurnSegment]) -> pd.DataFrame:
    """Converts a list of TurnSegment dataclasses into a structured pandas DataFrame."""
    if not turns:
        return pd.DataFrame(
            columns=[
                "turn_index",
                "turn_type",
                "start_sample",
                "gate_sample",
                "end_sample",
                "start_time",
                "gate_time",
                "end_time",
                "t1_entry",
                "t2_exit",
                "duration",
                "peak_roll_rate",
                "peak_acc_z",
            ]
        )

    return pd.DataFrame([t.__dict__ for t in turns])


@dataclass
class DualBandTurnKinematics:
    """High-bandwidth biomechanical features extracted via Dual-Band PCA projection.

    Follows the Multi-Scale / Dual-Band Inertial Processing paradigm:
    - Fasel et al. (2016, 2017): 1.0-1.5 Hz band for macroscopic turn topology and axis
      calibration; 4.0+ Hz band for true edge-switch angular velocity and snap.
    - Chardonnens et al. (2013): Quantifies peak angular velocity underestimation caused
      by 1.0 Hz smoothing (~20-30%).
    - Seel et al. (2014): Functional axis identification on low-pass macro motion to avoid
      covariance corruption from high-frequency chatter.

    Attributes:
        turn_index: Progressive 1-based index of the official race turn (1..12).
        turn_type: 'backside' or 'frontside'.
        start_time: Entry edge switch timestamp [s].
        end_time: Exit edge switch timestamp [s].
        peak_roll_macro_rad_s: Peak roll rate on the 1.0 Hz segmentation band [rad/s].
        peak_roll_hf_rad_s: True peak roll rate on the wideband (4.0 Hz) PCA projection [rad/s].
        underestimation_pct: Relative peak attenuation caused by 1.0 Hz filtering [%].
        edge_jerk_rad_s2: Peak angular acceleration (dp/dt) during edge engagement [rad/s^2].
        chatter_v3_rms_rad_s: High-frequency (>5 Hz) ice chatter RMS isolated on v3 [rad/s].
        v1_explained_var_pct: Variance captured by the primary roll eigenvector v1 [%].
    """

    turn_index: int
    turn_type: str
    start_time: float
    end_time: float
    peak_roll_macro_rad_s: float
    peak_roll_hf_rad_s: float
    underestimation_pct: float
    edge_jerk_rad_s2: float
    chatter_v3_rms_rad_s: float
    v1_explained_var_pct: float


def extract_dual_band_turn_kinematics(
    trial: TrialData,
    stance: str,
    seg_cutoff_hz: float = 1.0,
    pca_calib_cutoff_hz: float = 1.5,
    hf_cutoff_hz: float = 4.0,
    chatter_highpass_hz: float = 5.0,
    filter_order: int = 4,
) -> List[DualBandTurnKinematics]:
    """Extracts true high-bandwidth turn kinematics via Dual-Band PCA projection.

    Pipeline:
    1. Calibrate the 3D PCA orthonormal triad V = [v1, v2, v3] on the low-frequency
       macro turn band (`pca_calib_cutoff_hz`, default 1.5 Hz) so high-frequency ice
       chatter does not bias the covariance matrix (Seel et al., 2014).
    2. Segment the 12 official turns on the smooth `seg_cutoff_hz` (1.0 Hz) band to
       guarantee zero false-positive edge detections (Fasel et al., 2016).
    3. Project the wideband (`hf_cutoff_hz`, default 4.0 Hz) and raw gyroscope
       signals onto V to recover true peak roll velocity, angular jerk (edge snap),
       and orthogonal ice chatter on v3 (Chardonnens et al., 2013; Fasel et al., 2016).

    Args:
        trial: TrialData object containing synchronized IMU readings.
        stance: Athlete stance ('regular' -> shank_l, 'goofy' -> shank_r).
        seg_cutoff_hz: Low-pass cutoff for robust turn/gate segmentation [Hz].
        pca_calib_cutoff_hz: Low-pass cutoff for estimating the PCA covariance matrix [Hz].
        hf_cutoff_hz: Wideband low-pass cutoff for dynamic edge-switch metrics [Hz].
        chatter_highpass_hz: Frequency above which v3 energy is classified as chatter [Hz].
        filter_order: Butterworth filter order.

    Returns:
        List of DualBandTurnKinematics, one per segmented turn.
    """
    stance_lower = stance.lower()
    leading_shank = "shank_l" if stance_lower == "regular" else "shank_r"
    if leading_shank not in trial.sensors:
        raise KeyError(
            f"Leading shank '{leading_shank}' for stance '{stance}' not found in trial '{trial.trial_name}'."
        )

    sens = trial.sensors[leading_shank]
    fs = sens.fs
    time = sens.time
    dt = 1.0 / fs

    # 1. Calibrate PCA triad V on macro band (immune to high-frequency chatter)
    g_calib = butterworth_lowpass(sens.gyr, cutoff_hz=pca_calib_cutoff_hz, fs=fs, order=filter_order)
    g_mean = np.mean(g_calib, axis=0)
    g_centered = g_calib - g_mean
    cov = np.cov(g_centered, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    V = evecs[:, idx].copy()

    ref_sign = 1 if stance_lower == "regular" else -1
    if np.dot(V[:, 0], np.array([0.0, 1.0, 0.0])) * ref_sign < 0.0:
        V[:, 0] = -V[:, 0]
    if np.linalg.det(V) < 0.0:
        V[:, 2] = -V[:, 2]

    total_var = float(np.sum(evals))
    v1_var_pct = (float(evals[0]) / total_var * 100.0) if total_var > 1e-12 else 0.0

    # 2. Segment turns on smooth 1.0 Hz band
    turns = detect_turns(trial, stance=stance, cutoff_hz=seg_cutoff_hz, filter_order=filter_order)
    if not turns:
        return []

    # 3. Project macro (1.0 Hz), wideband (4.0 Hz), and raw signals onto V
    p_macro = (butterworth_lowpass(sens.gyr, cutoff_hz=seg_cutoff_hz, fs=fs, order=filter_order) - g_mean) @ V
    p_hf = (butterworth_lowpass(sens.gyr, cutoff_hz=hf_cutoff_hz, fs=fs, order=filter_order) - g_mean) @ V
    p_raw = (sens.gyr - g_mean) @ V

    # High-pass v3 chatter residual: v3_raw - LP(v3_raw, chatter_highpass_hz)
    v3_lp = butterworth_lowpass(p_raw[:, 2], cutoff_hz=chatter_highpass_hz, fs=fs, order=filter_order)
    v3_chatter = p_raw[:, 2] - v3_lp

    features: List[DualBandTurnKinematics] = []
    for tr in turns:
        m = (time >= tr.start_time) & (time <= tr.end_time)
        if not np.any(m):
            continue

        pk_macro = float(np.max(np.abs(p_macro[m, 0])))
        pk_hf = float(np.max(np.abs(p_hf[m, 0])))
        under_pct = ((pk_hf - pk_macro) / pk_hf * 100.0) if pk_hf > 1e-9 else 0.0

        dp_hf = np.gradient(p_hf[m, 0], dt)
        edge_jerk = float(np.max(np.abs(dp_hf)))
        chatter_rms = float(np.sqrt(np.mean(v3_chatter[m] ** 2)))

        features.append(
            DualBandTurnKinematics(
                turn_index=tr.turn_index,
                turn_type=tr.turn_type,
                start_time=tr.start_time,
                end_time=tr.end_time,
                peak_roll_macro_rad_s=round(pk_macro, 3),
                peak_roll_hf_rad_s=round(pk_hf, 3),
                underestimation_pct=round(under_pct, 2),
                edge_jerk_rad_s2=round(edge_jerk, 3),
                chatter_v3_rms_rad_s=round(chatter_rms, 3),
                v1_explained_var_pct=round(v1_var_pct, 2),
            )
        )

    return features


def dual_band_to_dataframe(features: List[DualBandTurnKinematics]) -> pd.DataFrame:
    """Converts a list of DualBandTurnKinematics dataclasses into a pandas DataFrame."""
    if not features:
        return pd.DataFrame(
            columns=[
                "turn_index",
                "turn_type",
                "start_time",
                "end_time",
                "peak_roll_macro_rad_s",
                "peak_roll_hf_rad_s",
                "underestimation_pct",
                "edge_jerk_rad_s2",
                "chatter_v3_rms_rad_s",
                "v1_explained_var_pct",
            ]
        )
    return pd.DataFrame([f.__dict__ for f in features])

