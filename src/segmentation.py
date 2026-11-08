"""Turn segmentation and 4-phase timing module for alpine snowboarding telemetry.

Implements the coupled gyroscope + accelerometer segmentation algorithm from the
bachelor thesis ('Analisi Cinematica delle Fasi di Curva nello Snowboard tramite Sensori Inerziali'):
1. Extracts the 13 strictly alternating edge switches (E_1 .. E_13) from the leading
   shank's anteroposterior angular velocity (omega_y, filtered at 1.0 Hz).
2. Within each edge-to-edge interval [E_k, E_{k+1}], locates the corresponding gate
   passage (G_k, 12 gates total) as the coupled local extremum of the leading shank's
   mediolateral acceleration (a_z, filtered at 1.0 Hz).
3. Decomposes each turn into its entry phase T1 (Edge_k -> Gate_k) and exit phase T2
   (Gate_k -> Edge_{k+1}), yielding the 4 temporal phases: T1Back, T2Back, T1Front, T2Front.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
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
    wy_filt = butterworth_lowpass(sens.gyr[:, 1], cutoff_hz=cutoff_hz, fs=fs, order=filter_order)
    az_filt = butterworth_lowpass(sens.acc[:, 2], cutoff_hz=cutoff_hz, fs=fs, order=filter_order)

    # 2. Find candidate positive and negative peaks on omega_y
    pos_pks, _ = find_peaks(wy_filt, distance=min_dist_samples, prominence=peak_prominence, height=peak_height)
    neg_pks, _ = find_peaks(-wy_filt, distance=min_dist_samples, prominence=peak_prominence, height=peak_height)

    events = [(int(idx), 1, float(abs(wy_filt[idx]))) for idx in pos_pks] + [
        (int(idx), -1, float(abs(wy_filt[idx]))) for idx in neg_pks
    ]
    events.sort(key=lambda x: x[0])

    # 3. Enforce strict sign alternation (+ / - / + / -)
    # If two consecutive detections share the same sign (e.g., an amateur double-wobble),
    # retain the dominant peak with higher angular velocity magnitude.
    alternating_events = []
    for ev in events:
        if not alternating_events:
            alternating_events.append(ev)
        elif alternating_events[-1][1] == ev[1]:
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

        # When entry omega_y > 0, mediolateral acceleration az reaches a local minimum at gate crossing;
        # when entry omega_y < 0, az reaches a local maximum at gate crossing.
        if wy_filt[e1] > 0:
            pks, _ = find_peaks(-sub_az)
            g_idx = e1 + int(pks[np.argmax(-sub_az[pks])]) if len(pks) > 0 else e1 + int(np.argmin(sub_az))
        else:
            pks, _ = find_peaks(sub_az)
            g_idx = e1 + int(pks[np.argmax(sub_az[pks])]) if len(pks) > 0 else e1 + int(np.argmax(sub_az))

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
