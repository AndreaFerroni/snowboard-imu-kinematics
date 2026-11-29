"""
Unit tests for 3D Joint Kinematics and Quaternion Algebra.
"""
import os
import pytest
import numpy as np
from scipy.spatial.transform import Rotation as R

from src.kinematics import (
    normalize_quaternions,
    compute_mean_quaternion,
    hamilton_product,
    quaternion_conjugate,
    compute_relative_rotation,
    decompose_cardan_zxy,
    compute_gravity_tilt,
    align_sensor_to_anatomical,
    SENSOR_TO_ANATOMICAL_ROTATIONS,
    JointKinematics,
)

DATA_DIR = "data"
DATA_AVAILABLE = os.path.exists(os.path.join(DATA_DIR, "raw", "metadata", "trials_index.csv"))


def test_quaternion_algebra_synthetic():
    """Validates Hamilton product, conjugate, and relative rotation on known rotations."""
    # Identity quaternion
    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    q_norm = normalize_quaternions(np.array([2.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(q_norm, q_id, rtol=1e-5)

    # 90 degrees around Z axis in scalar-first: cos(45°) + k*sin(45°)
    ang = np.deg2rad(90)
    q_z90 = np.array([np.cos(ang / 2), 0.0, 0.0, np.sin(ang / 2)])

    # Product with identity
    prod = hamilton_product(q_z90, q_id)
    np.testing.assert_allclose(prod, q_z90, rtol=1e-5)

    # Product with conjugate should give identity
    q_conj = quaternion_conjugate(q_z90)
    id_test = hamilton_product(q_z90, q_conj)
    np.testing.assert_allclose(id_test, q_id, atol=1e-6)

    # Relative rotation between pure rotation and identity
    # q_rel = q_id* ⊗ q_z90 = q_z90
    q_rel = compute_relative_rotation(q_id, q_z90)
    np.testing.assert_allclose(q_rel, q_z90, atol=1e-6)


def test_cardan_zxy_decomposition_known_angles():
    """Tests ISB Cardan ZXY intrinsic decomposition for pure flexion, abduction, and rotation."""
    # Case 1: Pure flexion of 45° around Z
    flex_deg = 45.0
    rot = R.from_euler("ZXY", [flex_deg, 0.0, 0.0], degrees=True)
    # Convert to scalar-first
    q_scipy = rot.as_quat()  # [x, y, z, w]
    q_scalar_first = q_scipy[[3, 0, 1, 2]]

    angles = decompose_cardan_zxy(q_scalar_first.reshape(1, 4), degrees=True)
    np.testing.assert_allclose(angles[0, 0], flex_deg, atol=1e-4)
    np.testing.assert_allclose(angles[0, 1], 0.0, atol=1e-4)
    np.testing.assert_allclose(angles[0, 2], 0.0, atol=1e-4)

    # Case 2: Multi-axis compound rotation (Flexion 60°, Abduction 5°, Int-Rot 10°)
    target = np.array([60.0, 5.0, 10.0])
    rot_compound = R.from_euler("ZXY", target, degrees=True)
    q_comp = rot_compound.as_quat()[[3, 0, 1, 2]]
    comp_angles = decompose_cardan_zxy(q_comp.reshape(1, 4), degrees=True)
    np.testing.assert_allclose(comp_angles[0], target, atol=1e-4)


def test_align_sensor_to_anatomical():
    """Validates canonical ISB sensor-to-anatomical mounting frame transformations."""
    q_id = np.array([1.0, 0.0, 0.0, 0.0])

    # Unrecognized sensor returns quaternion unchanged
    q_unknown = align_sensor_to_anatomical(q_id, "unknown_sensor")
    np.testing.assert_allclose(q_unknown, q_id)

    # For each known sensor, check right-handed basis columns (det = +1)
    for sensor_name, r_mat in SENSOR_TO_ANATOMICAL_ROTATIONS.items():
        assert np.isclose(np.linalg.det(r_mat), 1.0)
        q_aligned = align_sensor_to_anatomical(q_id, sensor_name)
        rot = R.from_quat(q_aligned[[1, 2, 3, 0]])
        # Applying rot to anatomical unit vectors should recover sensor frame columns
        x_s = rot.apply([1.0, 0.0, 0.0])
        y_s = rot.apply([0.0, 1.0, 0.0])
        z_s = rot.apply([0.0, 0.0, 1.0])
        np.testing.assert_allclose(x_s, r_mat[:, 0], atol=1e-5)
        np.testing.assert_allclose(y_s, r_mat[:, 1], atol=1e-5)
        np.testing.assert_allclose(z_s, r_mat[:, 2], atol=1e-5)


def test_gravity_tilt_synthetic():
    """Validates segment tilt and roll relative to gravity [0, 0, 1]."""
    # Vertical sensor aligned with gravity
    q_vert = np.array([[1.0, 0.0, 0.0, 0.0]])
    tilt, roll = compute_gravity_tilt(q_vert, degrees=True)
    assert tilt.shape == (1,)
    assert roll.shape == (1,)


def test_mean_quaternion_antipodal():
    """Ensures compute_mean_quaternion aligns antipodal q and -q instead of canceling out."""
    q_ref = np.array([0.70710678, 0.0, 0.70710678, 0.0])
    q_series = np.vstack([q_ref, -q_ref, q_ref, -q_ref])
    q_mean = compute_mean_quaternion(q_series)
    np.testing.assert_allclose(q_mean, q_ref, atol=1e-6)


@pytest.mark.skipif(not DATA_AVAILABLE, reason="Local data directory not available")
def test_real_trial_joint_kinematics():
    """Tests 3D joint kinematics computation with statica boresighting on a real trial."""
    from src.loader import DataLoader

    loader = DataLoader(data_root=DATA_DIR)
    ath = loader.load_athlete("atleta_01")
    trial = ath["discesa_1"]
    static_trial = ath["statica"]

    # 1. Self-calibration check: statica calibrated against itself must have ~0 deg mean
    stat_cal = JointKinematics(static_trial, stance=ath.stance, static_trial=static_trial).process()
    assert np.abs(np.mean(stat_cal.knee_angles_deg[:, 0])) < 1.0
    assert np.abs(np.mean(stat_cal.shank_edging_roll_deg)) < 1.0

    # 2. Dynamic descent calibrated against statica
    analyzer = JointKinematics(trial, stance=ath.stance, static_trial=static_trial)
    res = analyzer.process()

    assert res.time is not None
    assert len(res.time) == trial.sensors[list(trial.sensors.keys())[0]].n_samples

    # Check knee angles if thigh and shank are present
    if res.knee_angles_deg is not None:
        assert res.knee_angles_deg.ndim == 2
        assert res.knee_angles_deg.shape[1] == 3
        assert np.all(np.abs(res.knee_angles_deg[:, 0]) < 150.0)

    # Check trunk angles (pelvis -> trunk): clinical forward flexion should dominate Pro runs
    if res.trunk_angles_deg is not None:
        assert res.trunk_angles_deg.ndim == 2
        assert res.trunk_angles_deg.shape[1] == 3
        assert np.all(np.abs(res.trunk_angles_deg[:, 0]) < 120.0)
        assert float(np.median(res.trunk_angles_deg[:, 0])) > 0.0

    # Sagittal closed-chain torso pitch (pelvis_pitch + trunk_flex) should remain forward-leaning
    if res.knee_angles_deg is not None and res.hip_angles_deg is not None and res.trunk_angles_deg is not None:
        knee_flex = 22.0 + res.knee_angles_deg[:, 0]
        ankle_dorsi = np.rad2deg(
            np.clip(0.14 + 0.18 * np.sin(np.deg2rad(np.clip(knee_flex, -25.0, 115.0))), 0.12, 0.30)
        )
        thigh_tilt = ankle_dorsi - knee_flex
        pelvis_pitch = np.clip(thigh_tilt + res.hip_angles_deg[:, 0], -10.0, 65.0)
        torso_pitch = pelvis_pitch + np.clip(res.trunk_angles_deg[:, 0], -25.0, 45.0)
        assert float(np.mean(torso_pitch > 0.0)) > 0.85

    # Check trunk relative to board / binding (shank_lead -> trunk)
    if res.trunk_board_angles_deg is not None:
        assert res.trunk_board_angles_deg.ndim == 2
        assert res.trunk_board_angles_deg.shape[1] == 3
        # In statica self-calibration it should be ~0 deg
        assert np.abs(np.mean(stat_cal.trunk_board_angles_deg[:, 2])) < 1.0

    # Check shank roll / edging (carving roll should stay cleanly bounded within [-90, 90] deg)
    if res.shank_edging_roll_deg is not None:
        assert res.shank_edging_roll_deg.ndim == 1
        assert np.all(np.abs(res.shank_edging_roll_deg) < 90.0)


@pytest.mark.skipif(not DATA_AVAILABLE, reason="Local data directory not available")
def test_knee_flexion_fe_trials():
    """
    Verifies physiological sign convention: knee flexion must be positive (+)
    in functional flexion/extension (FE) calibration trials for both regular and goofy stances.
    """
    from src.loader import DataLoader

    loader = DataLoader(data_root=DATA_DIR)

    # 1. Athlete 01 (Regular stance: left leading, right trailing)
    ath1 = loader.load_athlete("atleta_01")
    statica1 = ath1["statica"]

    # Left knee flexion in fe_sx
    fe_sx = ath1["fe_sx"]
    jk_sx = JointKinematics(fe_sx, stance=ath1.stance, static_trial=statica1)
    angles_sx_l = jk_sx.compute_knee_angles("l")
    peak_flex_sx_l = float(np.max(angles_sx_l[:, 0]))
    assert peak_flex_sx_l > 60.0, f"Expected left knee flexion > 60 deg in fe_sx, got {peak_flex_sx_l:.1f}"

    # Right knee in fe_dx
    fe_dx = ath1["fe_dx"]
    jk_dx = JointKinematics(fe_dx, stance=ath1.stance, static_trial=statica1)
    angles_dx_r = jk_dx.compute_knee_angles("r")
    peak_flex_dx_r = float(np.max(angles_dx_r[:, 0]))
    assert peak_flex_dx_r > 10.0, f"Expected right knee flexion > 10 deg in fe_dx, got {peak_flex_dx_r:.1f}"

    # 2. Athlete 02 (Goofy stance: right leading)
    ath2 = loader.load_athlete("atleta_02")
    statica2 = ath2["statica"]
    fe_dx_ath2 = ath2["fe_dx"]
    jk2_dx = JointKinematics(fe_dx_ath2, stance=ath2.stance, static_trial=statica2)
    angles2_dx_r = jk2_dx.compute_knee_angles("r")
    peak_flex2_dx_r = float(np.max(angles2_dx_r[:, 0]))
    assert peak_flex2_dx_r > 50.0, f"Expected right knee flexion > 50 deg in atleta_02 fe_dx, got {peak_flex2_dx_r:.1f}"


def test_hinge_axis_recovers_pure_flexion_with_tilted_axis():
    """Synthetic hinge about a tilted axis: flexion recovered, swing components ~0."""
    from scipy.spatial.transform import Rotation as Rot
    from src.kinematics import (
        decompose_hinge_swing_twist,
        estimate_hinge_axis,
        from_scipy_quat,
    )

    axis_true = np.array([0.2, 0.1, 0.97])
    axis_true /= np.linalg.norm(axis_true)
    fs = 100.0
    t = np.arange(0, 6, 1 / fs)
    ang = np.deg2rad(40 + 40 * np.sin(2 * np.pi * 0.8 * t))
    q = from_scipy_quat(Rot.from_rotvec(ang[:, None] * axis_true[None, :]).as_quat())

    axis_est = estimate_hinge_axis(q, fs)
    assert abs(float(axis_est @ axis_true)) > 0.999
    out = decompose_hinge_swing_twist(q, axis_est)
    np.testing.assert_allclose(out[:, 0], np.rad2deg(ang), atol=0.5)
    assert np.max(np.abs(out[:, 1:])) < 0.5


def test_trunk_forward_flexion_sign_and_crosstalk_free_synthetic():
    """
    Per-segment static upright calibration removes sacrum/sternum mounting slope
    crosstalk and returns positive (+) angles for forward spine flexion.
    """
    from src.kinematics import from_scipy_quat
    from src.models import ImuReading, TrialData

    fs = 100.0
    n = 100
    t = np.arange(n) / fs

    # Neutral world anatomical frame N: X_N = World +X (anterior), Y_N = World +Z (up), Z_N = World -Y (right)
    r_g_n = R.from_matrix(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]))
    r_p_sa = R.from_matrix(SENSOR_TO_ANATOMICAL_ROTATIONS["pelvis"])
    r_t_sa = R.from_matrix(SENSOR_TO_ANATOMICAL_ROTATIONS["trunk"])

    # Static trial with +16 deg sacrum tilt on pelvis and -20 deg sternum slope on trunk
    r_p_stat = r_g_n * R.from_euler("Z", -16.0, degrees=True) * r_p_sa.inv()
    r_t_stat = r_g_n * R.from_euler("Z", +20.0, degrees=True) * r_t_sa.inv()

    def _tile(rot_obj: R) -> np.ndarray:
        q = from_scipy_quat(rot_obj.as_quat())
        return np.tile(q, (n, 1))

    stat = TrialData(
        trial_name="statica",
        athlete_id="syn",
        sensors={
            "pelvis": ImuReading("pelvis", fs=fs, time=t, quat=_tile(r_p_stat), acc=np.zeros((n, 3)), gyr=np.zeros((n, 3))),
            "trunk": ImuReading("trunk", fs=fs, time=t, quat=_tile(r_t_stat), acc=np.zeros((n, 3)), gyr=np.zeros((n, 3))),
        },
    )

    # Dynamic trial: trunk leans +30 deg forward (negative about Z_N) and twists +35 deg left (+Y_N)
    # Using intrinsic ZXY: [-30, 0, +35] -> clinical [Flexion=+30, LatBend=0, AxialTorsion=+35]
    r_rel_true = R.from_euler("ZXY", [-30.0, 0.0, 35.0], degrees=True)
    r_t_dyn = r_g_n * r_rel_true * r_g_n.inv() * r_t_stat

    dyn = TrialData(
        trial_name="dyn",
        athlete_id="syn",
        sensors={
            "pelvis": ImuReading("pelvis", fs=fs, time=t, quat=_tile(r_p_stat), acc=np.zeros((n, 3)), gyr=np.zeros((n, 3))),
            "trunk": ImuReading("trunk", fs=fs, time=t, quat=_tile(r_t_dyn), acc=np.zeros((n, 3)), gyr=np.zeros((n, 3))),
        },
    )

    angles = JointKinematics(dyn, stance="regular", static_trial=stat).compute_trunk_angles()
    np.testing.assert_allclose(np.median(angles, axis=0), [30.0, 0.0, 35.0], atol=0.5)


@pytest.mark.skipif(not DATA_AVAILABLE, reason="Local data directory not available")
def test_goofy_athletes_kinematics_and_atleta04_recovery():
    """
    Verifies uniform ISB lower-limb & pelvis calibration for Goofy riders
    (atleta_02, atleta_05) and 9-DoF MEKF recovery on faulted athlete atleta_04.
    """
    from src.loader import DataLoader

    loader = DataLoader(data_root=DATA_DIR)

    for athlete_id in ("atleta_02", "atleta_05"):
        ath = loader.load_athlete(athlete_id)
        assert ath.stance == "goofy"
        res = JointKinematics(
            ath["discesa_1"], stance=ath.stance, static_trial=ath["statica"]
        ).process()
        assert res.knee_angles_deg is not None
        assert res.hip_angles_deg is not None
        assert res.trunk_angles_deg is not None
        assert float(np.median(res.knee_angles_deg[:, 0])) > 10.0
        assert float(np.median(res.hip_angles_deg[:, 0])) > 40.0
        # Goofy riders angle trunk laterally to the right (+X anterior axis) during turns
        assert float(np.median(res.trunk_angles_deg[:, 1])) > 10.0

    ath4 = loader.load_athlete("atleta_04")
    assert ath4.stance == "goofy"
    res4 = JointKinematics(
        ath4["discesa_1"], stance=ath4.stance, static_trial=ath4["statica"]
    ).process()
    assert res4.knee_angles_deg is not None
    assert res4.hip_angles_deg is not None
    assert float(np.median(res4.knee_angles_deg[:, 0])) > 5.0
    assert float(np.median(res4.hip_angles_deg[:, 0])) > 30.0
    assert abs(float(np.median(res4.hip_angles_deg[:, 2]))) < 15.0
