"""Unit tests for src/orientation_ekf.py (6-state MEKF orientation reconstruction)."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from src.loader import DataLoader
from src.orientation_ekf import OrientationEKF, quaternion_geodesic_error_deg

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_AVAILABLE = (DATA_DIR / "raw" / "metadata" / "trials_index.csv").exists()


def test_orientation_ekf_recovers_synthetic_rotation_and_bias():
    """MEKF recovers 3D orientation (< 2 deg) and unknown gyro bias from synthetic IMU."""
    fs = 100.0
    dt = 1.0 / fs
    t = np.arange(0.0, 12.0, dt)
    n = len(t)

    # Smooth 3-axis sinusoidal angular velocity
    omega_true = np.column_stack(
        [
            0.6 * np.sin(2.0 * np.pi * 0.3 * t),
            0.5 * np.cos(2.0 * np.pi * 0.25 * t),
            0.8 * np.sin(2.0 * np.pi * 0.2 * t),
        ]
    )
    rot_true = [R.identity()]
    for k in range(1, n):
        rot_true.append(rot_true[-1] * R.from_rotvec(omega_true[k] * dt))

    q_xyzw = np.array([r.as_quat() for r in rot_true])
    q_true_wxyz = np.column_stack([q_xyzw[:, 3], q_xyzw[:, :3]])

    g_world = np.array([0.0, 0.0, 9.80665])
    m_world = np.array([0.45, 0.0, -0.89])

    acc = np.array([r.inv().apply(g_world) for r in rot_true])
    mag = np.array([r.inv().apply(m_world) for r in rot_true])
    bias_true = np.array([0.04, -0.06, 0.05])
    gyr = omega_true + bias_true[None, :]

    ekf = OrientationEKF(fs=fs, sigma_bias_rw=0.002)
    res = ekf.process(acc, gyr, mag=mag)

    err = quaternion_geodesic_error_deg(res.quat_wxyz, q_true_wxyz)
    assert res.used_mag is True
    assert float(np.median(err[200:])) < 2.0
    np.testing.assert_allclose(res.gyro_bias_rads[-1], bias_true, atol=0.015)


@pytest.mark.skipif(not DATA_AVAILABLE, reason="Local OPAL dataset under data/ not present")
def test_orientation_ekf_tracks_opal_pelvis_with_magnetometer():
    """DataLoader populates mag and MEKF tracks OPAL pelvis orientation within 15 deg."""
    loader = DataLoader(str(DATA_DIR))
    ath = loader.load_athlete("atleta_01")
    stat_p = ath["statica"]["pelvis"]
    run_p = ath["discesa_1"]["pelvis"]

    assert run_p.mag is not None and run_p.mag.shape == run_p.acc.shape

    b0 = np.mean(stat_p.gyr, axis=0)
    res = OrientationEKF(fs=run_p.fs).process(
        run_p.acc, run_p.gyr, mag=run_p.mag, initial_bias_rads=b0, q_init=run_p.quat[0]
    )
    err = quaternion_geodesic_error_deg(res.quat_wxyz, run_p.quat)
    assert float(np.median(err)) < 15.0
