"""
Real 3D Inertial Dead Reckoning (INS), Slope Estimation & Carving Slip Angle.

Reconstructs the 3D piste trajectory (X_downhill, Y_drop, Z_lateral),
estimated piste slope angle (alpha_slope), board yaw heading (psi_board),
velocity course angle (psi_vel), and carving slip angle (beta_slip = psi_board - psi_vel)
using drift-bounded zero-phase high-pass lateral double integration and
world-frame CoM speed integration.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from src.dynamics import GRAVITY_MS2, DynamicsResults
from src.filter import butterworth_lowpass
from src.segmentation import TurnSegment


@dataclass
class DeadReckoningResults:
    """Container for real 3D inertial Dead Reckoning trajectory, EKF bias, and slip kinematics."""

    time: np.ndarray
    x_piste_m: np.ndarray
    y_drop_m: np.ndarray
    z_piste_m: np.ndarray
    vx_ms: np.ndarray
    vz_ms: np.ndarray
    psi_board_deg: np.ndarray
    psi_vel_deg: np.ndarray
    slip_angle_deg: np.ndarray
    slip_rms_deg: float
    estimated_slope_deg: float
    acc_bias_lat_ms2: np.ndarray


def _highpass(x: np.ndarray, cutoff_hz: float, fs: float) -> np.ndarray:
    """Zero-phase high-pass filter obtained by subtracting a 4th-order Butterworth low-pass."""
    return x - butterworth_lowpass(x, cutoff_hz=cutoff_hz, fs=fs)


def estimate_slope_angle_deg(
    dyn: DynamicsResults,
    turns: Optional[List[TurnSegment]] = None,
    fs: float = 200.0,
    default_slope_deg: float = 18.0,
) -> float:
    """
    Estimates the piste slope inclination angle (degrees) from the world-frame
    specific force vector f_world = a_world + [0, 0, g] at edge switches (Ek).

    At edge switches, lateral edging and centripetal acceleration vanish, so on
    low-friction snow the normal reaction tilts forward from vertical by ~alpha_slope.
    """
    if not turns:
        return default_slope_deg

    f_world = dyn.a_world_ms2 + np.array([0.0, 0.0, GRAVITY_MS2])
    f_lp = butterworth_lowpass(f_world, cutoff_hz=1.5, fs=fs)
    e_idxs = [t.start_sample for t in turns] + [turns[-1].end_sample]
    e_idxs = [int(np.clip(idx, 0, len(f_lp) - 1)) for idx in e_idxs]

    f_ek = f_lp[e_idxs]
    norms = np.linalg.norm(f_ek, axis=1)
    valid = norms > 5.0
    if not np.any(valid):
        return default_slope_deg

    angles = np.rad2deg(np.arccos(np.clip(f_ek[valid, 2] / norms[valid], -1.0, 1.0)))
    est = float(np.median(angles))
    return float(np.clip(est, 5.0, 35.0))


def _integrate_lateral_highpass(
    a_lat: np.ndarray,
    fs: float,
    cutoff_hz: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Transparent drift-bounded lateral integration via zero-phase high-pass filtering.

    Without external position measurements (GPS/gate coordinates), a lateral position
    Kalman filter adds complexity without ground-truth observability. Instead, we remove
    sub-turn DC/drift (< cutoff_hz) before each integration step.
    """
    dt = 1.0 / fs
    a_hp = _highpass(a_lat, cutoff_hz=cutoff_hz, fs=fs)
    bias_est = a_lat - a_hp
    vz = _highpass(np.cumsum(a_hp) * dt, cutoff_hz=cutoff_hz, fs=fs)
    z_piste = _highpass(np.cumsum(vz) * dt, cutoff_hz=cutoff_hz, fs=fs)
    return z_piste, vz, bias_est


class InertialDeadReckoner:
    """
    Performs drift-bounded 3D inertial Dead Reckoning on an inclined slalom piste
    using zero-phase high-pass double integration (without artificial position EKF).
    """

    def __init__(
        self,
        fs: float = 200.0,
        slope_deg: float = 18.0,
        estimate_slope: bool = True,
    ):
        self.fs = fs
        self.slope_deg = slope_deg
        self.estimate_slope = estimate_slope

    def process(
        self,
        dyn: DynamicsResults,
        turns: Optional[List[TurnSegment]] = None,
        edging_roll_deg: Optional[np.ndarray] = None,
    ) -> DeadReckoningResults:
        """Runs 3D drift-bounded inertial Dead Reckoning on BodyDynamics outputs."""
        n = len(dyn.time)
        # Derive the real sampling rate from the time vector (guards against a wrong `fs`).
        if n > 1:
            fs_real = 1.0 / float(np.median(np.diff(dyn.time)))
            if np.isfinite(fs_real) and abs(fs_real - self.fs) > 0.5:
                self.fs = fs_real
        dt = 1.0 / self.fs

        if turns and len(turns) >= 1:
            m = (dyn.time >= turns[0].start_time) & (dyn.time <= turns[-1].end_time)
            if int(np.sum(m)) < 50:
                m = np.ones(n, dtype=bool)
        else:
            m = np.ones(n, dtype=bool)

        est_slope = (
            estimate_slope_angle_deg(dyn, turns=turns, fs=self.fs, default_slope_deg=self.slope_deg)
            if self.estimate_slope
            else self.slope_deg
        )

        # 1. Cross-piste lateral axis via PCA on horizontal world acceleration
        a_xy = dyn.a_world_ms2[:, :2]
        cov = np.cov(a_xy[m].T)
        _, evecs = np.linalg.eigh(cov)
        e_lat = evecs[:, 1]
        a_lat = a_xy @ e_lat

        # 2. Real board yaw from integrating slope-corrected gyroscope yaw rate
        cos_slope = float(np.cos(np.deg2rad(self.slope_deg)))
        om_slope = dyn.omega_yaw_rads / cos_slope
        psi_board_rad = _highpass(np.cumsum(om_slope) * dt, cutoff_hz=0.12, fs=self.fs)

        # Align arbitrary PCA eigenvector sign (+e_lat vs -e_lat) using quick HP double-integral
        vz_quick = _highpass(np.cumsum(_highpass(a_lat, 0.14, self.fs)) * dt, 0.14, self.fs)
        if float(np.std(vz_quick[m])) > 1e-4 and float(np.std(psi_board_rad[m])) > 1e-4:
            if float(np.corrcoef(vz_quick[m], psi_board_rad[m])[0, 1]) < 0.0:
                a_lat = -a_lat

        # 3. Transparent zero-phase high-pass double integration for [z, v_z, low-freq drift]
        v_tot = dyn.v_com_ms
        z_piste, vz, b_a = _integrate_lateral_highpass(a_lat=a_lat, fs=self.fs)

        # 4. Downhill forward speed, integrated downhill coordinate, and vertical drop
        vx = np.sqrt(np.maximum(v_tot ** 2 - vz ** 2, (0.5 * v_tot) ** 2))
        x_piste = np.cumsum(vx) * dt
        x_piste = x_piste - x_piste[0]
        y_drop = -x_piste * float(np.tan(np.deg2rad(self.slope_deg)))

        psi_vel_rad = np.arctan2(vz, vx)
        slip_rad = psi_board_rad - psi_vel_rad
        slip_deg = np.rad2deg(slip_rad)
        slip_rms = float(np.sqrt(np.mean(slip_deg[m] ** 2)))

        return DeadReckoningResults(
            time=dyn.time,
            x_piste_m=x_piste,
            y_drop_m=y_drop,
            z_piste_m=z_piste,
            vx_ms=vx,
            vz_ms=vz,
            psi_board_deg=np.rad2deg(psi_board_rad),
            psi_vel_deg=np.rad2deg(psi_vel_rad),
            slip_angle_deg=slip_deg,
            slip_rms_deg=slip_rms,
            estimated_slope_deg=est_slope,
            acc_bias_lat_ms2=b_a,
        )
