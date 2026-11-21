"""
Error-State (Multiplicative) Extended Kalman Filter (MEKF) for 3D IMU Orientation Estimation.

Reconstructs body-to-world unit quaternions [w, x, y, z] and 3D gyroscope bias [rad/s]
directly from raw calibrated IMU streams (accelerometers, gyroscopes, and optional
magnetometers), enabling direct comparison against APDM OPAL's proprietary orientation
algorithm and recovery of sensors with corrupted onboard quaternions.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from src.kinematics import normalize_quaternions


@dataclass
class OrientationEKFResult:
    """Container for MEKF-reconstructed orientation, gyro bias, and innovation diagnostics."""

    quat_wxyz: np.ndarray        # (N, 4) body-to-world unit quaternions [w, x, y, z]
    gyro_bias_rads: np.ndarray   # (N, 3) estimated 3D gyroscope bias [rad/s]
    used_mag: bool               # Whether magnetometer updates were active


def _skew(v: np.ndarray) -> np.ndarray:
    """Returns the 3x3 skew-symmetric matrix [v]_x such that [v]_x u = v x u."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=float,
    )


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two [w, x, y, z] quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def _rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
    """Converts a 3D rotation vector [rad] to a unit quaternion [w, x, y, z]."""
    angle = float(np.linalg.norm(rv))
    if angle < 1e-12:
        q = np.array([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]], dtype=float)
        return q / np.linalg.norm(q)
    half = 0.5 * angle
    axis = rv / angle
    return np.array([np.cos(half), *(np.sin(half) * axis)], dtype=float)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Converts unit quaternion [w, x, y, z] to 3x3 rotation matrix R (body -> world)."""
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _init_orientation_from_acc_mag(
    acc0: np.ndarray,
    mag0: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Initializes body-to-world quaternion [w, x, y, z] from gravity (Z_W = +Up)
    and optional magnetometer (X_W = Magnetic North).
    """
    z_b = acc0 / max(float(np.linalg.norm(acc0)), 1e-9)  # +Z_W expressed in body frame
    if mag0 is not None and float(np.linalg.norm(mag0)) > 1e-6:
        m_b = mag0 / float(np.linalg.norm(mag0))
        # East/West horizontal axis: y_b = z_b x m_b (points West when z_b=Up, m_b=North)
        y_b = np.cross(z_b, m_b)
        if float(np.linalg.norm(y_b)) > 1e-6:
            y_b /= float(np.linalg.norm(y_b))
            x_b = np.cross(y_b, z_b)
            x_b /= float(np.linalg.norm(x_b))
            # Columns of R_wb^T are world axes in body frame -> rows of R_wb
            R_wb = np.vstack([x_b, y_b, z_b])
            q_xyzw = R.from_matrix(R_wb).as_quat()
            q0 = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)
            m_world = R_wb @ m_b
            b_ref = np.array([np.hypot(m_world[0], m_world[1]), 0.0, m_world[2]], dtype=float)
            b_ref /= max(float(np.linalg.norm(b_ref)), 1e-9)
            return q0 / np.linalg.norm(q0), b_ref

    # Gravity-only initialization (yaw = 0)
    ref_x = np.array([1.0, 0.0, 0.0]) if abs(z_b[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    y_b = np.cross(z_b, ref_x)
    y_b /= float(np.linalg.norm(y_b))
    x_b = np.cross(y_b, z_b)
    R_wb = np.vstack([x_b, y_b, z_b])
    q_xyzw = R.from_matrix(R_wb).as_quat()
    q0 = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)
    return q0 / np.linalg.norm(q0), None


def quaternion_geodesic_error_deg(q_est: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """
    Computes the per-sample geodesic rotation angle (degrees) between two
    [w, x, y, z] quaternion time series: 2 * arccos(|<q_est, q_ref>|).
    """
    qe = normalize_quaternions(q_est)
    qr = normalize_quaternions(q_ref)
    dots = np.clip(np.abs(np.sum(qe * qr, axis=1)), 0.0, 1.0)
    return np.rad2deg(2.0 * np.arccos(dots))


class OrientationEKF:
    """
    6-state Error-State (Multiplicative) Extended Kalman Filter (MEKF) for 3D IMU orientation:
        Nominal state: (q [w,x,y,z], b_g [3])
        Error state:   dx = [delta_theta (3, body frame), delta_b_g (3)]^T

    Measurement updates:
      1. Gravity vector from accelerometer (adaptive noise inflated during high-G turns).
      2. Optional magnetometer vector (stabilizes heading/yaw against gyro drift).
    """

    def __init__(
        self,
        fs: float = 200.0,
        sigma_gyro_rads: float = 0.015,
        sigma_bias_rw: float = 1e-4,
        sigma_acc_base: float = 0.06,
        acc_dyn_gain: float = 1.0,
        acc_gate_ms2: float = 2.5,
        sigma_mag: float = 0.10,
        gravity_ms2: float = 9.80665,
    ):
        self.fs = fs
        self.sigma_gyro_rads = sigma_gyro_rads
        self.sigma_bias_rw = sigma_bias_rw
        self.sigma_acc_base = sigma_acc_base
        self.acc_dyn_gain = acc_dyn_gain
        self.acc_gate_ms2 = acc_gate_ms2
        self.sigma_mag = sigma_mag
        self.gravity_ms2 = gravity_ms2

    def process(
        self,
        acc: np.ndarray,
        gyr: np.ndarray,
        mag: Optional[np.ndarray] = None,
        initial_bias_rads: Optional[np.ndarray] = None,
        q_init: Optional[np.ndarray] = None,
    ) -> OrientationEKFResult:
        """Runs the MEKF forward over calibrated (acc, gyr, optional mag) arrays."""
        n = len(acc)
        dt = 1.0 / self.fs
        used_mag = mag is not None and len(mag) == n

        # Initialize nominal orientation from early samples (or provided q_init)
        n0 = min(20, n)
        acc0 = np.mean(acc[:n0], axis=0)
        mag0 = np.mean(mag[:n0], axis=0) if used_mag else None
        q_est0, b_ref = _init_orientation_from_acc_mag(acc0, mag0)
        if q_init is not None:
            q = np.asarray(q_init, dtype=float)
            q = q / np.linalg.norm(q)
            if used_mag:
                m_w = _quat_to_rotmat(q) @ (mag0 / max(float(np.linalg.norm(mag0)), 1e-9))
                b_ref = np.array([np.hypot(m_w[0], m_w[1]), 0.0, m_w[2]], dtype=float)
                b_ref /= max(float(np.linalg.norm(b_ref)), 1e-9)
        else:
            q = q_est0

        b_g = (
            np.asarray(initial_bias_rads, dtype=float).copy()
            if initial_bias_rads is not None
            else np.zeros(3, dtype=float)
        )

        # Error-state covariance P (6x6): tighter bias prior when initial_bias_rads is provided
        p_b0 = 1e-4 if initial_bias_rads is not None else 0.02
        P = np.diag([0.05, 0.05, 0.15, p_b0, p_b0, p_b0])
        Q_d = np.diag(
            [
                *([ (self.sigma_gyro_rads ** 2) * dt ] * 3),
                *([ (self.sigma_bias_rw ** 2) * dt ] * 3),
            ]
        )

        quats = np.zeros((n, 4), dtype=float)
        biases = np.zeros((n, 3), dtype=float)
        quats[0] = q
        biases[0] = b_g

        e_z = np.array([0.0, 0.0, 1.0], dtype=float)
        I6 = np.eye(6, dtype=float)

        for k in range(1, n):
            # 1. Propagate nominal quaternion & error covariance
            omega = gyr[k] - b_g
            q = _quat_mul(q, _rotvec_to_quat(omega * dt))
            q /= np.linalg.norm(q)

            F = np.eye(6, dtype=float)
            F[:3, :3] = np.eye(3) - _skew(omega) * dt
            F[:3, 3:] = -np.eye(3) * dt
            P = F @ P @ F.T + Q_d

            # 2. Accelerometer gravity measurement update (gated during high-G turns)
            acc_norm = float(np.linalg.norm(acc[k]))
            dyn_excess = abs(acc_norm - self.gravity_ms2)
            if acc_norm > 1.0 and dyn_excess <= self.acc_gate_ms2:
                z_acc = acc[k] / acc_norm
                R_wb = _quat_to_rotmat(q)
                h_acc = R_wb.T @ e_z
                H_acc = np.zeros((3, 6), dtype=float)
                H_acc[:, :3] = _skew(h_acc)

                sig_a = self.sigma_acc_base + self.acc_dyn_gain * dyn_excess
                R_acc = (sig_a ** 2) * np.eye(3)

                S = H_acc @ P @ H_acc.T + R_acc
                K = P @ H_acc.T @ np.linalg.inv(S)
                dx = K @ (z_acc - h_acc)
                IKH = I6 - K @ H_acc
                P = IKH @ P @ IKH.T + K @ R_acc @ K.T

                q = _quat_mul(q, _rotvec_to_quat(dx[:3]))
                q /= np.linalg.norm(q)
                b_g = b_g + dx[3:]

            # 3. Optional magnetometer heading update
            if used_mag and b_ref is not None:
                mag_norm = float(np.linalg.norm(mag[k]))
                if mag_norm > 1e-6:
                    z_mag = mag[k] / mag_norm
                    R_wb = _quat_to_rotmat(q)
                    h_mag = R_wb.T @ b_ref
                    H_mag = np.zeros((3, 6), dtype=float)
                    H_mag[:, :3] = _skew(h_mag)
                    R_mag = (self.sigma_mag ** 2) * np.eye(3)

                    S = H_mag @ P @ H_mag.T + R_mag
                    K = P @ H_mag.T @ np.linalg.inv(S)
                    dx = K @ (z_mag - h_mag)
                    IKH = I6 - K @ H_mag
                    P = IKH @ P @ IKH.T + K @ R_mag @ K.T

                    q = _quat_mul(q, _rotvec_to_quat(dx[:3]))
                    q /= np.linalg.norm(q)
                    b_g = b_g + dx[3:]

            # Keep quaternion hemisphere continuous
            if float(np.dot(q, quats[k - 1])) < 0.0:
                q = -q
            quats[k] = q
            biases[k] = b_g

        return OrientationEKFResult(
            quat_wxyz=quats,
            gyro_bias_rads=biases,
            used_mag=used_mag,
        )
