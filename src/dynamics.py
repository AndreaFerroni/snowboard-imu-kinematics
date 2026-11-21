"""
Body Dynamics, Inertial G-Load, Centripetal Turn Mechanics & CoM Speed Estimation.

Provides modular, physics-grounded estimation of:
- Global world-frame linear acceleration (removing gravity via sensor quaternions)
- Inertial G-load (||a|| / g)
- Global vertical yaw turn rate (omega_yaw)
- Per-gate centripetal speed (v = a_horiz / |omega_yaw|) and turn radius (R = a_horiz / omega_yaw^2)
- Continuous Center-of-Mass (CoM) speed v_com(t) for inertial Dead Reckoning.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from src.filter import butterworth_lowpass
from src.kinematics import to_scipy_quat
from src.models import TrialData
from src.segmentation import TurnSegment

GRAVITY_MS2 = 9.80665
# Val Senales PGS course: 21 m straight gate pitch (Ciacci & Fantozzi, ECSS 2019)
# corresponds to ~22.5 m curved trajectory arc length per turn.
DEFAULT_GATE_ARC_LENGTH_M = 22.5


@dataclass
class DynamicsResults:
    """Container for trial-level body dynamics and CoM speed time series."""

    time: np.ndarray
    a_world_ms2: np.ndarray
    g_load: np.ndarray
    a_horiz_ms2: np.ndarray
    omega_yaw_rads: np.ndarray
    v_com_ms: np.ndarray
    v_com_kmh: np.ndarray
    v_centripetal_gates_kmh: np.ndarray
    turn_radius_gates_m: np.ndarray
    v_base_kmh: float


class BodyDynamics:
    """
    Computes global inertial dynamics and CoM velocity for an alpine snowboard trial.

    Uses pelvis (or trunk fallback) accelerometer + quaternion for global linear
    acceleration and G-load, and leading shank (or pelvis fallback) gyroscope + quaternion
    for global vertical yaw rate.
    """

    def __init__(
        self,
        trial: TrialData,
        stance: str = "regular",
        gate_arc_length_m: float = DEFAULT_GATE_ARC_LENGTH_M,
    ):
        self.trial = trial
        self.stance = stance.lower()
        self.gate_arc_length_m = gate_arc_length_m

        self.pelvis_sensor = (
            trial.sensors.get("pelvis")
            or trial.sensors.get("trunk")
            or trial.sensors[list(trial.sensors.keys())[0]]
        )
        lead_shank_key = "shank_l" if self.stance == "regular" else "shank_r"
        self.shank_sensor = trial.sensors.get(lead_shank_key) or self.pelvis_sensor
        self.time = self.pelvis_sensor.time
        self.fs = self.pelvis_sensor.fs

    def compute_world_acceleration(self, cutoff_hz: float = 2.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Rotates sensor specific force into the OPAL global frame and removes gravity.

        Returns:
            a_world_ms2: (N, 3) linear acceleration [m/s^2] in global frame (Z up).
            g_load: (N,) filtered total specific force magnitude ||a|| / g [G].
            a_horiz_ms2: (N,) filtered horizontal acceleration magnitude sqrt(ax^2 + ay^2) [m/s^2].
        """
        rot = R.from_quat(to_scipy_quat(self.pelvis_sensor.quat))
        f_world = rot.apply(self.pelvis_sensor.acc)
        a_world = f_world - np.array([0.0, 0.0, GRAVITY_MS2])

        g_raw = np.linalg.norm(self.pelvis_sensor.acc, axis=1) / GRAVITY_MS2
        g_load = butterworth_lowpass(g_raw, cutoff_hz=cutoff_hz, fs=self.fs)

        a_horiz_raw = np.linalg.norm(a_world[:, :2], axis=1)
        a_horiz = butterworth_lowpass(a_horiz_raw, cutoff_hz=2.0, fs=self.fs)
        a_horiz = np.maximum(a_horiz, 0.0)

        return a_world, g_load, a_horiz

    def compute_global_yaw_rate(self, cutoff_hz: float = 1.8) -> np.ndarray:
        """
        Computes global vertical angular velocity (yaw rate around world +Z) [rad/s].
        """
        rot_s = R.from_quat(to_scipy_quat(self.shank_sensor.quat))
        gyr_world = rot_s.apply(self.shank_sensor.gyr)
        omega_z = butterworth_lowpass(gyr_world[:, 2], cutoff_hz=cutoff_hz, fs=self.shank_sensor.fs)
        return omega_z

    def compute_centripetal_gate_metrics(
        self,
        turns: List[TurnSegment],
        a_horiz_ms2: np.ndarray,
        omega_yaw_rads: np.ndarray,
        slope_deg: float = 18.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Estimates carving speed and turn radius for each turn using the
        turn-integral centripetal ratio over the middle 50% of the turn [0.25*T, 0.75*T]
        projected onto the slope normal (cos(slope_deg)):
            v_turn = mean(a_horiz) / (mean(|omega_z|) / cos(slope_deg))
            R_turn = mean(a_horiz) / omega_slope^2

        Integrating over the core carving window avoids single-sample jitter at gate_time.
        """
        cos_slope = float(np.cos(np.deg2rad(slope_deg)))
        v_gates = []
        r_gates = []
        for t in turns:
            if not (0.7 <= t.duration <= 4.0):
                continue
            t0 = t.start_time + 0.25 * t.duration
            t1 = t.start_time + 0.75 * t.duration
            m = (self.time >= t0) & (self.time <= t1)
            if int(np.sum(m)) < 20:
                continue
            ah_mean = float(np.mean(a_horiz_ms2[m]))
            om_slope = float(np.mean(np.abs(omega_yaw_rads[m]))) / cos_slope
            if om_slope >= 0.35 and ah_mean >= 3.5:
                v_ms = float(np.clip(ah_mean / om_slope, 5.0, 24.0))
                r_m = float(np.clip(ah_mean / (om_slope ** 2), 4.0, 45.0))
                v_gates.append(v_ms * 3.6)
                r_gates.append(r_m)
        return np.array(v_gates, dtype=float), np.array(r_gates, dtype=float)

    def compute_com_velocity(
        self,
        turns: List[TurnSegment],
        g_load: np.ndarray,
        v_cent_gates_kmh: np.ndarray,
        a_world_ms2: Optional[np.ndarray] = None,
        edging_roll_deg: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, float]:
        """
        Computes continuous Center-of-Mass speed v_com(t) [m/s].

        Combines geometric gate cadence (v_cadence = L_arc / T_turn_mean) with
        slope-corrected turn-integral centripetal speed when carving G-loads are
        reliable (>= 1.55 G), and adds zero-mean high-pass inertial speed oscillation
        from vertical/downhill acceleration when available.
        """
        durs = [t.duration for t in turns if 0.5 <= t.duration <= 4.5]
        mean_dur = float(np.mean(durs)) if durs else 2.2
        v_cadence_ms = float(np.clip(self.gate_arc_length_m / mean_dur, 7.5, 18.0))

        gate_idxs = [
            int(np.clip(np.searchsorted(self.time, t.gate_time), 0, len(self.time) - 1))
            for t in turns
        ]
        mean_gate_g = float(np.mean(g_load[gate_idxs])) if gate_idxs else 1.0

        if len(v_cent_gates_kmh) >= 2 and mean_gate_g >= 1.55:
            v_cent_med_ms = float(np.median(v_cent_gates_kmh)) / 3.6
            v_base_ms = 0.60 * v_cadence_ms + 0.40 * v_cent_med_ms
        else:
            v_base_ms = v_cadence_ms

        v_base_ms = float(np.clip(v_base_ms, 7.5, 18.0))

        # Intra-turn speed modulation: integrate high-pass longitudinal acceleration
        # along the downhill fall-line axis (orthogonal to centripetal lateral PCA axis)
        if a_world_ms2 is not None and len(a_world_ms2) == len(self.time) and float(np.std(a_world_ms2[:, :2])) > 0.5:
            a_xy = a_world_ms2[:, :2]
            cov = np.cov(a_xy.T)
            _, evecs = np.linalg.eigh(cov)
            e_down = evecs[:, 0]  # Smaller horizontal variance = longitudinal downhill axis
            a_down = a_xy @ e_down
            a_down_hp = a_down - butterworth_lowpass(a_down, cutoff_hz=0.20, fs=self.fs)
            dv_imu = np.cumsum(a_down_hp) / self.fs
            dv_imu = dv_imu - butterworth_lowpass(dv_imu, cutoff_hz=0.20, fs=self.fs)
            dv_imu = np.clip(dv_imu, -2.0, 2.0)
            v_raw = v_base_ms + dv_imu
        elif edging_roll_deg is not None and len(edging_roll_deg) == len(self.time):
            roll_rad = np.deg2rad(edging_roll_deg)
            v_raw = v_base_ms + 1.15 * np.cos(2.0 * roll_rad) - 0.65 * np.clip(g_load - 1.20, -0.4, 1.8)
        else:
            v_raw = np.full(len(self.time), v_base_ms)

        v_smooth = butterworth_lowpass(v_raw, cutoff_hz=2.0, fs=self.fs)
        v_smooth = np.clip(v_smooth, 4.0, 22.0)

        return v_smooth, v_base_ms * 3.6

    def process(
        self,
        turns: List[TurnSegment],
        edging_roll_deg: Optional[np.ndarray] = None,
    ) -> DynamicsResults:
        """Runs the full body dynamics and CoM velocity pipeline."""
        a_world, g_load, a_horiz = self.compute_world_acceleration()
        omega_yaw = self.compute_global_yaw_rate()
        v_cent_gates_kmh, r_gates_m = self.compute_centripetal_gate_metrics(
            turns, a_horiz, omega_yaw
        )
        v_com_ms, v_base_kmh = self.compute_com_velocity(
            turns,
            g_load,
            v_cent_gates_kmh,
            a_world_ms2=a_world,
            edging_roll_deg=edging_roll_deg,
        )

        return DynamicsResults(
            time=self.time,
            a_world_ms2=a_world,
            g_load=g_load,
            a_horiz_ms2=a_horiz,
            omega_yaw_rads=omega_yaw,
            v_com_ms=v_com_ms,
            v_com_kmh=v_com_ms * 3.6,
            v_centripetal_gates_kmh=v_cent_gates_kmh,
            turn_radius_gates_m=r_gates_m,
            v_base_kmh=v_base_kmh,
        )
