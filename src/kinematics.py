"""
3D Joint Kinematics and Segment Orientation for Snowboard Biomechanics.

Provides vectorized quaternion transformations, relative joint angle decomposition
(ISB ZXY Cardan sequence: Flexion/Extension, Abduction/Adduction, Internal/External Rotation),
and segment tilt/edging angles relative to the global vertical gravity vector.
"""
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Union
import numpy as np
from scipy.spatial.transform import Rotation as R

from src.models import TrialData


def normalize_quaternions(quat: np.ndarray) -> np.ndarray:
    """
    Normalizes an array of quaternions to ensure unit length ||q|| = 1.0.

    Args:
        quat: Array of shape (..., 4).

    Returns:
        Unit quaternion array of same shape.
    """
    norms = np.linalg.norm(quat, axis=-1, keepdims=True)
    # Prevent divide-by-zero on degenerate zero quaternions
    norms = np.where(norms == 0, 1.0, norms)
    return quat / norms


def compute_mean_quaternion(quat: np.ndarray) -> np.ndarray:
    """
    Computes the mean unit quaternion from a static time series [w, x, y, z].
    Aligns antipodal signs (q and -q represent the same rotation) before averaging.

    Args:
        quat: Array of shape (N, 4) in Scalar-First [w, x, y, z] format.

    Returns:
        Single mean unit quaternion of shape (4,).
    """
    qn = normalize_quaternions(quat)
    if qn.ndim == 1:
        return qn
    # Align all samples to the hemisphere of the first sample to avoid q / -q cancellation
    dots = np.sum(qn * qn[0], axis=-1, keepdims=True)
    qn_aligned = np.where(dots < 0, -qn, qn)
    return normalize_quaternions(np.mean(qn_aligned, axis=0))


def hamilton_product(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Vectorized Hamilton product q = q1 ⊗ q2 for Scalar-First quaternions [w, x, y, z].

    Args:
        q1: Left quaternion array of shape (N, 4) or (4,).
        q2: Right quaternion array of shape (N, 4) or (4,).

    Returns:
        Product quaternion array of shape (N, 4).
    """
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return np.stack([w, x, y, z], axis=-1)


def quaternion_conjugate(quat: np.ndarray) -> np.ndarray:
    """
    Computes the conjugate (inverse for unit quaternions) [w, -x, -y, -z].

    Args:
        quat: Scalar-First quaternion array of shape (..., 4).

    Returns:
        Conjugate quaternion array of same shape.
    """
    conj = quat.copy()
    conj[..., 1:] = -conj[..., 1:]
    return conj


def to_scipy_quat(quat_scalar_first: np.ndarray) -> np.ndarray:
    """
    Converts from APDM/COMETA Scalar-First [w, x, y, z] to SciPy Scalar-Last [x, y, z, w].
    """
    return quat_scalar_first[..., [1, 2, 3, 0]]


def from_scipy_quat(quat_scalar_last: np.ndarray) -> np.ndarray:
    """
    Converts from SciPy Scalar-Last [x, y, z, w] to Scalar-First [w, x, y, z].
    """
    return quat_scalar_last[..., [3, 0, 1, 2]]


# ==============================================================================
# Sensor-to-Segment Anatomical Alignment (ISB Frame)
# ==============================================================================
# Standard ISB Segment Frame A = [X_A, Y_A, Z_A]:
#   +X_A: Anterior (Forward - Abduction/Adduction or Lateral Bending axis)
#   +Y_A: Superior (Upward against gravity - Internal/External Rotation or Axial Torsion axis)
#   +Z_A: Mediolateral Left (Flexion/Extension axis, X_A x Y_A, right-handed basis)
#
# Canonical rotation matrices R_S^A (columns are X_A, Y_A, Z_A expressed in sensor frame S):
#   - Left leg & front foot (mounted on left side, -X_S Up, +Y_S Forward, +Z_S Left):
#     X_A = [0, 1, 0]^T, Y_A = [-1, 0, 0]^T, Z_A = [0, 0, 1]^T
#   - Right leg (mounted on right side, -X_S Up, -Y_S Forward, -Z_S Left):
#     X_A = [0, -1, 0]^T, Y_A = [-1, 0, 0]^T, Z_A = [0, 0, -1]^T
#   - Trunk (mounted on sternum/chest, +X_S Up, +Z_S Forward, +Y_S Left):
#     X_A = [0, 0, 1]^T, Y_A = [1, 0, 0]^T, Z_A = [0, 1, 0]^T
#   - Pelvis (mounted on sacrum/back, +Y_S Up, -Z_S Forward, +X_S Left):
#     X_A = [0, 0, -1]^T, Y_A = [0, 1, 0]^T, Z_A = [1, 0, 0]^T
SENSOR_TO_ANATOMICAL_ROTATIONS: Dict[str, np.ndarray] = {
    "thigh_l": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float),
    "shank_l": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float),
    "foot_front": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float),
    "thigh_r": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float),
    "shank_r": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float),
    "trunk": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float),
    "pelvis": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float),
}

# Precomputed canonical sensor-to-anatomical quaternions q_S^A in Scalar-First [w, x, y, z]
SENSOR_TO_ANATOMICAL_QUAT: Dict[str, np.ndarray] = {
    sensor: from_scipy_quat(R.from_matrix(mat).as_quat())
    for sensor, mat in SENSOR_TO_ANATOMICAL_ROTATIONS.items()
}

# True uniform anatomical ISB bases for 3D joint/trunk decomposition:
# Every segment uses [+X_A Anterior, +Y_A Superior, +Z_A Right] (det = +1).
# Unlike SENSOR_TO_ANATOMICAL_ROTATIONS (kept untouched for legacy/segmentation),
# this corrects the mirrored lateral sensor orientation on left vs right lower limbs.
_TRUE_ISB_ROTATIONS: Dict[str, np.ndarray] = {
    "thigh_l": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float),
    "shank_l": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float),
    "foot_front": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float),
    "thigh_r": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float),
    "shank_r": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float),
    "trunk": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float),
    "pelvis": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float),
}


def align_sensor_to_anatomical(
    quat_scalar_first: np.ndarray,
    sensor_name: str,
) -> np.ndarray:
    """
    Transforms sensor orientation q_G^S(t) into anatomical segment frame orientation
    q_G^A(t) = q_G^S(t) ⊗ q_S^A using canonical sensor-to-anatomical mounting calibration.

    Args:
        quat_scalar_first: Sensor orientation array of shape (..., 4) in [w, x, y, z].
        sensor_name: Sensor identifier (e.g. 'thigh_l', 'shank_l', 'thigh_r', 'shank_r', 'trunk', 'pelvis').

    Returns:
        Segment orientation array of same shape in [w, x, y, z].
        If sensor_name is unrecognized, returns quat_scalar_first unchanged (identity calibration).
    """
    q_sa = SENSOR_TO_ANATOMICAL_QUAT.get(sensor_name)
    if q_sa is None:
        return quat_scalar_first

    q_norm = normalize_quaternions(quat_scalar_first)
    return normalize_quaternions(hamilton_product(q_norm, q_sa))


def compute_relative_rotation(
    q_prox: np.ndarray,
    q_dist: np.ndarray,
) -> np.ndarray:
    """
    Computes the relative joint rotation quaternion:
        q_rel = inv(q_prox) ⊗ q_dist = q_prox* ⊗ q_dist

    Both inputs are expected in Scalar-First format [w, x, y, z].

    Returns:
        Relative rotation quaternion in Scalar-First format [w, x, y, z].
    """
    q_prox_norm = normalize_quaternions(q_prox)
    q_dist_norm = normalize_quaternions(q_dist)

    # Invert proximal
    q_prox_inv = quaternion_conjugate(q_prox_norm)
    return normalize_quaternions(hamilton_product(q_prox_inv, q_dist_norm))


def decompose_cardan_zxy(
    q_rel_scalar_first: np.ndarray,
    degrees: bool = True,
) -> np.ndarray:
    """
    Decomposes a relative joint quaternion into ISB-recommended Cardan angles (Z-X-Y intrinsic):
        - Z: Flexion (+) / Extension (-) around Mediolateral axis
        - X: Abduction (+) / Adduction (-) around Anterior axis
        - Y: Internal (+) / External (-) Rotation around Superior axis

    Args:
        q_rel_scalar_first: Relative quaternion array of shape (N, 4) in [w, x, y, z].
        degrees: If True, returns angles in degrees; otherwise radians.

    Returns:
        Angles array of shape (N, 3): columns are [Z, X, Y].
    """
    q_scipy = to_scipy_quat(normalize_quaternions(q_rel_scalar_first))
    rot = R.from_quat(q_scipy)
    angles = rot.as_euler("ZXY", degrees=degrees)
    if angles.ndim == 2 and angles.shape[0] > 1:
        period = 360.0 if degrees else 2.0 * np.pi
        angles = np.unwrap(angles, period=period, axis=0)
    return angles


def compute_gravity_tilt(
    q_sensor_scalar_first: np.ndarray,
    q_static_mean: Optional[np.ndarray] = None,
    degrees: bool = True,
    return_pitch: bool = False,
    is_anatomical: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Computes segment tilt, lateral edging roll, and optional sagittal pitch relative to gravity.

    When `q_static_mean` (from the athlete's upright 'statica' trial) is provided,
    gravity projected into the static pose serves as the exact anatomical zero-reference
    (removing sensor mounting tilt and boot forward-lean / canting).

    In the ISB Anatomical Frame (+X Anterior, +Y Superior, +Z Left):
        - Lateral edging roll (in Y-Z frontal plane): roll angle around anterior X axis
        - Sagittal pitch (in X-Y sagittal plane): forward tilt / dorsiflexion around mediolateral Z axis
        - Total 3D inclination tilt: angle from static vertical reference

    Args:
        q_sensor_scalar_first: Orientation in [w, x, y, z] of shape (..., 4).
        q_static_mean: Optional mean static quaternion of shape (4,) for boresighting.
        degrees: If True, returns angles in degrees; otherwise radians.
        return_pitch: If True, returns (tilt, roll, pitch); otherwise (tilt, roll).
        is_anatomical: If True, treats orientation as ISB Anatomical Frame (+X Ant, +Y Sup, +Z Left);
                       otherwise treats as raw sensor frame (-X Up, +Z Left).

    Returns:
        (total_tilt, lateral_edging_roll[, sagittal_pitch]) in degrees or radians.
    """
    is_1d = q_sensor_scalar_first.ndim == 1
    q_scipy = to_scipy_quat(normalize_quaternions(q_sensor_scalar_first))
    rot = R.from_quat(q_scipy)

    g_world = np.array([0.0, 0.0, 1.0])
    g_local = rot.inv().apply(g_world)
    u_dyn = np.atleast_2d(g_local)

    if is_anatomical:
        # Anatomical frame A: +X Anterior, +Y Superior/Up, +Z Mediolateral Left
        if q_static_mean is not None:
            rot_stat = R.from_quat(to_scipy_quat(normalize_quaternions(q_static_mean)))
            u_stat = rot_stat.inv().apply(g_world)
            u_stat = u_stat / np.linalg.norm(u_stat)

            dot_g = np.clip(np.sum(u_dyn * u_stat, axis=-1), -1.0, 1.0)
            tilt_rad = np.arccos(dot_g)

            du_x = u_dyn[:, 0] - u_stat[0]
            du_z = u_dyn[:, 2] - u_stat[2]
            du_xz = np.column_stack([du_x, du_z])

            # Functional Principal-Axis Calibration (Fasel et al., 2016; Brodie et al., 2008):
            # In alpine snowboarding, the leading boot binding is rotated by a stance angle
            # beta_binding (~40° to 60°) relative to the snowboard longitudinal axis.
            # When dynamic carving oscillations are present (std > 0.12), PCA on the horizontal
            # gravity excursion (du_x, du_z) identifies the true board edging plane (e_edge)
            # and decouples orthogonal ankle dorsiflexion / sagittal pitch (e_pitch).
            if len(u_dyn) > 10 and np.linalg.norm(np.std(du_xz, axis=0)) > 0.12:
                cov = np.cov(du_xz.T)
                _, evecs = np.linalg.eigh(cov)
                e_edge = evecs[:, 1]
                if e_edge[1] < 0:
                    e_edge = -e_edge
                e_pitch = np.array([e_edge[1], -e_edge[0]])
            else:
                e_edge = np.array([0.0, 1.0])
                e_pitch = np.array([1.0, 0.0])

            u_edge = du_xz @ e_edge
            u_pitch = du_xz @ e_pitch

            roll_rad = np.arctan2(u_edge, u_dyn[:, 1])
            pitch_rad = np.arctan2(u_pitch, np.sqrt(u_dyn[:, 1] ** 2 + u_edge ** 2))
        else:
            tilt_rad = np.arccos(np.clip(np.abs(u_dyn[:, 1]), -1.0, 1.0))
            roll_rad = np.arctan2(u_dyn[:, 2], u_dyn[:, 1])
            pitch_rad = np.arctan2(u_dyn[:, 0], np.sqrt(u_dyn[:, 1] ** 2 + u_dyn[:, 2] ** 2))
    else:
        # Raw sensor frame: -X Up, +Z Left, +Y Forward
        if q_static_mean is not None:
            rot_stat = R.from_quat(to_scipy_quat(normalize_quaternions(q_static_mean)))
            g_stat = rot_stat.inv().apply(g_world)
            g_stat = g_stat / np.linalg.norm(g_stat)

            dot_g = np.clip(np.sum(u_dyn * g_stat, axis=-1), -1.0, 1.0)
            tilt_rad = np.arccos(dot_g)

            roll_dyn = np.arctan2(u_dyn[:, 2], -u_dyn[:, 0])
            roll_stat = np.arctan2(g_stat[2], -g_stat[0])
            roll_rad = (roll_dyn - roll_stat + np.pi) % (2.0 * np.pi) - np.pi
            pitch_rad = np.zeros_like(roll_rad)
        else:
            tilt_rad = np.arccos(np.clip(np.abs(u_dyn[:, 0]), -1.0, 1.0))
            roll_rad = np.arctan2(u_dyn[:, 2], -u_dyn[:, 0])
            pitch_rad = np.zeros_like(roll_rad)

    if degrees:
        tilt, roll, pitch = np.rad2deg(tilt_rad), np.rad2deg(roll_rad), np.rad2deg(pitch_rad)
    else:
        tilt, roll, pitch = tilt_rad, roll_rad, pitch_rad

    if is_1d:
        tilt, roll, pitch = tilt[0], roll[0], pitch[0]

    if return_pitch:
        return tilt, roll, pitch
    return tilt, roll


def reconstruct_quat_from_acc_gyr(
    acc: np.ndarray,
    gyr: np.ndarray,
    fs: float,
    alpha: float = 0.985,
) -> np.ndarray:
    """
    Reconstructs a drift-free 3D orientation quaternion [w, x, y, z] (sensor -> world, +Z up)
    from accelerometer and bias-corrected gyroscope using a non-linear complementary filter.

    Used automatically as a fallback when an OPAL sensor exhibits a corrupted onboard
    Kalman/magnetometer quaternion or large MEMS gyroscope bias (e.g., atleta_04 thigh_r).
    """
    n = len(acc)
    dt = 1.0 / fs
    quats = np.zeros((n, 4), dtype=float)

    g0 = acc[0] / max(float(np.linalg.norm(acc[0])), 1e-6)
    target = np.array([0.0, 0.0, 1.0])
    v = np.cross(g0, target)
    c = float(np.dot(g0, target))
    if np.linalg.norm(v) < 1e-6:
        rot_cur = R.identity() if c > 0 else R.from_rotvec([np.pi, 0.0, 0.0])
    else:
        rot_cur = R.from_rotvec((v / np.linalg.norm(v)) * np.arccos(np.clip(c, -1.0, 1.0)))

    q0_xyzw = rot_cur.as_quat()
    quats[0] = [q0_xyzw[3], q0_xyzw[0], q0_xyzw[1], q0_xyzw[2]]

    for k in range(1, n):
        rot_pred = rot_cur * R.from_rotvec(gyr[k] * dt)
        acc_norm = float(np.linalg.norm(acc[k]))
        # Trust gravity tilt correction only near 1g to avoid centrifugal distortion in turns
        if 7.5 < acc_norm < 12.5:
            g_pred_world = rot_pred.apply(acc[k] / acc_norm)
            err_axis = np.cross(g_pred_world, target)
            err_sin = float(np.linalg.norm(err_axis))
            if err_sin > 1e-6:
                err_angle = np.arcsin(np.clip(err_sin, -1.0, 1.0))
                rot_corr = R.from_rotvec((err_axis / err_sin) * ((1.0 - alpha) * err_angle))
                rot_cur = rot_corr * rot_pred
            else:
                rot_cur = rot_pred
        else:
            rot_cur = rot_pred

        qk = rot_cur.as_quat()
        quats[k] = [qk[3], qk[0], qk[1], qk[2]]

    return normalize_quaternions(quats)


def estimate_hinge_axis(
    q_rel: np.ndarray,
    fs: float,
    top_fraction: float = 0.5,
    max_tilt_deg: float = 20.0,
) -> np.ndarray:
    """
    Functional hinge-axis estimation (Seel-style, PCA variant).

    The relative angular velocity of a hinge-like joint (knee) is dominated by rotation
    about one fixed axis expressed in the proximal frame. We take the dominant eigenvector
    of sum(w w^T) over the fastest `top_fraction` of samples. Sign is fixed so the axis
    has a positive component along +Z_A (mediolateral flexion axis), and tilt from
    [0, 0, 1] is bounded to `max_tilt_deg` to prevent runaway drift into longitudinal yaw.

    Args:
        q_rel: (N, 4) relative quaternion [w, x, y, z] (distal w.r.t. proximal, proximal frame).
        fs: sampling rate [Hz].
        top_fraction: fraction of fastest samples used in PCA.
        max_tilt_deg: maximum cone half-angle away from +Z_A [deg].
    Returns:
        Unit vector (3,) in the proximal anatomical frame.
    """
    rot = R.from_quat(to_scipy_quat(normalize_quaternions(q_rel)))
    if len(rot) < 3:
        return np.array([0.0, 0.0, 1.0])
    omega = (rot[1:] * rot[:-1].inv()).as_rotvec() * fs
    speed = np.linalg.norm(omega, axis=1)
    keep = speed >= np.quantile(speed, 1.0 - top_fraction)
    w = omega[keep]
    if len(w) < 3 or float(np.max(speed)) < 1e-6:
        return np.array([0.0, 0.0, 1.0])
    _, evecs = np.linalg.eigh(w.T @ w)
    axis = evecs[:, -1]
    if axis[2] < 0:
        axis = -axis
    axis = axis / np.linalg.norm(axis)
    xy_norm = float(np.hypot(axis[0], axis[1]))
    sin_max = float(np.sin(np.deg2rad(max_tilt_deg)))
    if max_tilt_deg < 90.0 and xy_norm > sin_max:
        cos_max = float(np.cos(np.deg2rad(max_tilt_deg)))
        scale = sin_max / xy_norm
        axis = np.array([axis[0] * scale, axis[1] * scale, cos_max], dtype=float)
    return axis


def decompose_hinge_swing_twist(q_rel: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """
    Swing-twist decomposition about a hinge `axis` (proximal frame).

    Returns (N, 3) degrees: [twist about hinge (flexion), swing about anterior-ish axis
    (abduction), swing about the third axis (rotation)]. The hinge angle is unwrapped.
    """
    q = normalize_quaternions(q_rel).copy()
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    q[q[:, 0] < 0] *= -1.0  # keep w >= 0 so twist is within +-180 deg
    proj = q[:, 1:] @ axis
    twist = np.rad2deg(2.0 * np.arctan2(proj, q[:, 0]))
    # twist quaternion and swing = q * conj(twist)
    half = np.deg2rad(twist) / 2.0
    q_tw = np.column_stack([np.cos(half), np.sin(half)[:, None] * axis[None, :]])
    swing = hamilton_product(q, quaternion_conjugate(q_tw))
    sw_rv = R.from_quat(to_scipy_quat(normalize_quaternions(swing))).as_rotvec()
    ref = np.array([1.0, 0.0, 0.0])
    a1 = ref - (ref @ axis) * axis
    a1 /= np.linalg.norm(a1)
    a2 = np.cross(axis, a1)
    abd = np.rad2deg(sw_rv @ a1)
    rot_ = np.rad2deg(sw_rv @ a2)
    return np.column_stack([np.unwrap(twist, period=360.0), abd, rot_])


@dataclass
class JointKinematicsResult:
    """
    Container for extracted 3D joint kinematic time series.
    """
    time: np.ndarray
    knee_angles_deg: Optional[np.ndarray] = None       # Shape (N, 3): [Flexion, Abduction, Rotation]
    hip_angles_deg: Optional[np.ndarray] = None        # Shape (N, 3): [Flexion, Abduction, Rotation]
    trunk_angles_deg: Optional[np.ndarray] = None      # Shape (N, 3): [Flexion, Lateral Bending, Axial Torsion] (pelvis -> trunk)
    trunk_board_angles_deg: Optional[np.ndarray] = None# Shape (N, 3): [Flexion, Lateral Bending, Axial Torsion] (board/shank -> trunk)
    shank_edging_roll_deg: Optional[np.ndarray] = None # Shape (N,): lateral edging angle
    shank_tilt_deg: Optional[np.ndarray] = None        # Shape (N,): segment tilt from vertical
    shank_pitch_deg: Optional[np.ndarray] = None       # Shape (N,): sagittal forward pitch / dorsiflexion


class JointKinematics:
    """
    High-level analyzer for 3D multi-body joint kinematics from synchronized IMU trials.
    Supports optional static upright calibration ('statica' trial) for anatomical boresighting.
    """

    def __init__(
        self,
        trial: TrialData,
        stance: str = "regular",
        static_trial: Optional[TrialData] = None,
    ):
        self.trial = trial
        self.stance = stance.lower()
        self.static_trial = static_trial

        # Leading leg naming: Regular -> left leg leads; Goofy -> right leg leads
        self.leading_side = "l" if self.stance == "regular" else "r"
        self.trailing_side = "r" if self.stance == "regular" else "l"
        self._quat_cache: dict[tuple[int, str], tuple[np.ndarray, bool]] = {}

    def _get_healthy_quat(self, sensor_key: str, trial_obj: TrialData) -> tuple[np.ndarray, bool]:
        """
        Returns (quat_wxyz, needs_yaw_align).
        Automatically repairs sensors whose static trial shows a corrupted gyro bias
        (||mean(gyr)|| > 0.15 rad/s) or quaternion-vs-gravity mismatch (> 15 deg).
        When valid magnetometer data is present, runs high-G-gated 9-DoF OrientationEKF
        (already Magnetic North aligned -> needs_yaw_align=False); falls back to 6-DoF
        yaw-free acc+gyr reconstruction (needs_yaw_align=True) only when mag is absent.
        """
        cache_key = (id(trial_obj), sensor_key)
        if cache_key in self._quat_cache:
            return self._quat_cache[cache_key]

        sens = trial_obj[sensor_key]
        needs_repair = False
        gyr_bias = np.zeros(3, dtype=float)

        if self.static_trial is not None and sensor_key in self.static_trial.sensors:
            stat_sens = self.static_trial[sensor_key]
            if stat_sens.gyr is not None:
                gyr_bias = np.mean(stat_sens.gyr, axis=0)
                if float(np.linalg.norm(gyr_bias)) > 0.15:
                    needs_repair = True
            if not needs_repair and stat_sens.quat is not None and stat_sens.acc is not None:
                rot_s = R.from_quat(to_scipy_quat(normalize_quaternions(stat_sens.quat)))
                g_world = np.mean(rot_s.apply(stat_sens.acc), axis=0)
                g_norm = float(np.linalg.norm(g_world))
                if g_norm > 1e-3:
                    tilt_err_deg = float(np.rad2deg(np.arccos(np.clip(g_world[2] / g_norm, -1.0, 1.0))))
                    if tilt_err_deg > 15.0:
                        needs_repair = True

        if needs_repair and sens.acc is not None and sens.gyr is not None:
            has_valid_mag = (
                sens.mag is not None
                and len(sens.mag) == len(sens.acc)
                and np.all(np.isfinite(sens.mag))
                and float(np.median(np.linalg.norm(sens.mag, axis=1))) > 1e-6
            )
            if has_valid_mag:
                from src.orientation_ekf import OrientationEKF

                ekf = OrientationEKF(
                    fs=float(sens.fs),
                    sigma_gyro_rads=0.008,
                    sigma_acc_base=0.8,
                    acc_dyn_gain=5.0,
                    acc_gate_ms2=0.6,
                    sigma_mag=0.8,
                )
                q_fixed = ekf.process(
                    acc=sens.acc,
                    gyr=sens.gyr,
                    mag=sens.mag,
                    initial_bias_rads=gyr_bias,
                ).quat_wxyz
                res = (q_fixed, False)
            else:
                q_fixed = reconstruct_quat_from_acc_gyr(sens.acc, sens.gyr - gyr_bias, sens.fs)
                res = (q_fixed, True)
        else:
            res = (sens.quat, False)

        self._quat_cache[cache_key] = res
        return res

    @staticmethod
    def _align_reconstructed_yaw_to_partner(
        q_rec_raw: np.ndarray,
        rec_key: str,
        q_partner_raw: np.ndarray,
        partner_key: str,
    ) -> np.ndarray:
        """
        Rotates a reconstructed quaternion around world +Z so its true anatomical
        Anterior axis (+X_A) matches the healthy partner sensor's heading at t=0.
        """
        r_rec_isb = R.from_matrix(_TRUE_ISB_ROTATIONS.get(rec_key, np.eye(3)))
        r_part_isb = R.from_matrix(_TRUE_ISB_ROTATIONS.get(partner_key, np.eye(3)))
        r_rec_a0 = R.from_quat(to_scipy_quat(normalize_quaternions(q_rec_raw[0]))) * r_rec_isb
        r_part_a0 = R.from_quat(to_scipy_quat(normalize_quaternions(q_partner_raw[0]))) * r_part_isb
        ant_rec = r_rec_a0.apply([1.0, 0.0, 0.0])
        ant_part = r_part_a0.apply([1.0, 0.0, 0.0])
        delta_yaw = float(np.arctan2(ant_part[1], ant_part[0]) - np.arctan2(ant_rec[1], ant_rec[0]))
        r_z = R.from_rotvec([0.0, 0.0, delta_yaw])
        r_all = r_z * R.from_quat(to_scipy_quat(normalize_quaternions(q_rec_raw)))
        q_xyzw = r_all.as_quat()
        return np.column_stack([q_xyzw[:, 3], q_xyzw[:, :3]])

    def _compute_joint_angles(
        self,
        prox_key: str,
        dist_key: str,
        sequence: str = "zxy",
        hinge: bool = False,
    ) -> np.ndarray:
        """
        Shared helper to compute ISB angles between proximal and distal sensors,
        aligning both to their anatomical segment frames and applying static boresighting
        when `static_trial` contains both sensors.
        """
        if prox_key not in self.trial.sensors or dist_key not in self.trial.sensors:
            raise KeyError(
                f"Missing required sensors: '{prox_key}' and/or '{dist_key}' "
                f"(available: {self.trial.sensor_names})"
            )

        q_prox_raw, prox_reconstructed = self._get_healthy_quat(prox_key, self.trial)
        q_dist_raw, dist_reconstructed = self._get_healthy_quat(dist_key, self.trial)
        if q_prox_raw is None or q_dist_raw is None:
            raise ValueError(f"Quaternions not available for '{prox_key}' / '{dist_key}'")

        # If one sensor was reconstructed from acc+gyr (arbitrary yaw=0), align its initial
        # global yaw to the healthy partner's anatomical Anterior axis at t=0
        if prox_reconstructed and not dist_reconstructed:
            q_prox_raw = self._align_reconstructed_yaw_to_partner(q_prox_raw, prox_key, q_dist_raw, dist_key)
        elif dist_reconstructed and not prox_reconstructed:
            q_dist_raw = self._align_reconstructed_yaw_to_partner(q_dist_raw, dist_key, q_prox_raw, prox_key)

        # a) Align both sensors to anatomical segment frames
        q_prox = align_sensor_to_anatomical(q_prox_raw, prox_key)
        q_dist = align_sensor_to_anatomical(q_dist_raw, dist_key)

        # b) Relative rotation: q_rel = inv(q_prox^A) ⊗ q_dist^A
        q_rel = compute_relative_rotation(q_prox, q_dist)

        # c) Boresight against upright static trial (using repaired quats if applicable)
        if (
            self.static_trial is not None
            and prox_key in self.static_trial.sensors
            and dist_key in self.static_trial.sensors
        ):
            qs_prox_raw, s_prox_rec = self._get_healthy_quat(prox_key, self.static_trial)
            qs_dist_raw, s_dist_rec = self._get_healthy_quat(dist_key, self.static_trial)
            if qs_prox_raw is not None and qs_dist_raw is not None:
                if s_prox_rec and not s_dist_rec:
                    qs_prox_raw = self._align_reconstructed_yaw_to_partner(
                        qs_prox_raw, prox_key, qs_dist_raw, dist_key
                    )
                elif s_dist_rec and not s_prox_rec:
                    qs_dist_raw = self._align_reconstructed_yaw_to_partner(
                        qs_dist_raw, dist_key, qs_prox_raw, prox_key
                    )
                qs_prox = align_sensor_to_anatomical(qs_prox_raw, prox_key)
                qs_dist = align_sensor_to_anatomical(qs_dist_raw, dist_key)
                q_prox_mean = compute_mean_quaternion(qs_prox)
                q_dist_mean = compute_mean_quaternion(qs_dist)
                q_rel_static = compute_relative_rotation(q_prox_mean, q_dist_mean)
                q_rel_static_inv = quaternion_conjugate(q_rel_static)
                if q_rel.ndim == 2:
                    q_rel = hamilton_product(q_rel, q_rel_static_inv[None, :])
                else:
                    q_rel = hamilton_product(q_rel, q_rel_static_inv)

        # d) Decompose angles:
        if hinge:
            fs = float(self.trial[prox_key].fs)
            axis = estimate_hinge_axis(q_rel, fs)
            return decompose_hinge_swing_twist(q_rel, axis)

        if sequence.lower() == "zyx":
            q_scipy = to_scipy_quat(normalize_quaternions(q_rel))
            rot = R.from_quat(q_scipy)
            zyx = rot.as_euler("zyx", degrees=True)
            if zyx.ndim == 2 and zyx.shape[0] > 1:
                zyx = np.unwrap(zyx, period=360.0, axis=0)
            return zyx[:, [0, 2, 1]] if zyx.ndim == 2 else zyx[[0, 2, 1]]

        return decompose_cardan_zxy(q_rel, degrees=True)

    def _get_static_calibrated_rotations(
        self,
        prox_key: str,
        dist_key: str,
    ) -> Tuple[R, R]:
        """
        Loads healthy (repaired if faulted) proximal and distal orientations in `self.trial`
        and maps them onto a shared uniform gravity-aligned anatomical neutral frame
        N = [+X Anterior, +Y Superior, +Z Right] via per-segment static calibration.
        Falls back to `_TRUE_ISB_ROTATIONS` uncalibrated alignment when `static_trial`
        lacks the required sensors.
        """
        if prox_key not in self.trial.sensors or dist_key not in self.trial.sensors:
            raise KeyError(
                f"Missing required sensors: '{prox_key}' and/or '{dist_key}' "
                f"(available: {self.trial.sensor_names})"
            )

        q_prox_raw, prox_rec = self._get_healthy_quat(prox_key, self.trial)
        q_dist_raw, dist_rec = self._get_healthy_quat(dist_key, self.trial)
        if q_prox_raw is None or q_dist_raw is None:
            raise ValueError(f"Quaternions not available for '{prox_key}' / '{dist_key}'")

        if prox_rec and not dist_rec:
            q_prox_raw = self._align_reconstructed_yaw_to_partner(
                q_prox_raw, prox_key, q_dist_raw, dist_key
            )
        elif dist_rec and not prox_rec:
            q_dist_raw = self._align_reconstructed_yaw_to_partner(
                q_dist_raw, dist_key, q_prox_raw, prox_key
            )

        r_prox_dyn = R.from_quat(to_scipy_quat(normalize_quaternions(q_prox_raw)))
        r_dist_dyn = R.from_quat(to_scipy_quat(normalize_quaternions(q_dist_raw)))

        if (
            self.static_trial is not None
            and prox_key in self.static_trial.sensors
            and dist_key in self.static_trial.sensors
        ):
            qs_prox_raw, sp_rec = self._get_healthy_quat(prox_key, self.static_trial)
            qs_dist_raw, sd_rec = self._get_healthy_quat(dist_key, self.static_trial)
            if qs_prox_raw is not None and qs_dist_raw is not None:
                if sp_rec and not sd_rec:
                    qs_prox_raw = self._align_reconstructed_yaw_to_partner(
                        qs_prox_raw, prox_key, qs_dist_raw, dist_key
                    )
                elif sd_rec and not sp_rec:
                    qs_dist_raw = self._align_reconstructed_yaw_to_partner(
                        qs_dist_raw, dist_key, qs_prox_raw, prox_key
                    )

                r_prox_stat = R.from_quat(to_scipy_quat(compute_mean_quaternion(qs_prox_raw)))
                r_dist_stat = R.from_quat(to_scipy_quat(compute_mean_quaternion(qs_dist_raw)))

                # Anchor neutral Anterior horizontal heading on pelvis (preferred), else trunk, else prox_key
                anchor_key = prox_key
                r_anchor_stat = r_prox_stat
                for cand in ("pelvis", "trunk", prox_key):
                    if cand == prox_key:
                        anchor_key = prox_key
                        r_anchor_stat = r_prox_stat
                        break
                    if cand in self.static_trial.sensors:
                        q_cand, cand_rec = self._get_healthy_quat(cand, self.static_trial)
                        if q_cand is not None and not cand_rec:
                            anchor_key = cand
                            r_anchor_stat = R.from_quat(to_scipy_quat(compute_mean_quaternion(q_cand)))
                            break

                r_anchor_isb = R.from_matrix(_TRUE_ISB_ROTATIONS.get(anchor_key, np.eye(3)))
                x_fwd = (r_anchor_stat * r_anchor_isb).apply([1.0, 0.0, 0.0])
                x_fwd[2] = 0.0
                norm_fwd = float(np.linalg.norm(x_fwd))
                x_fwd = (x_fwd / norm_fwd) if norm_fwd > 1e-6 else np.array([1.0, 0.0, 0.0])
                y_up = np.array([0.0, 0.0, 1.0])
                z_right = np.cross(x_fwd, y_up)
                z_right /= float(np.linalg.norm(z_right))
                r_g_n = R.from_matrix(np.column_stack([x_fwd, y_up, z_right]))

                r_prox_cal = r_prox_dyn * (r_prox_stat.inv() * r_g_n)
                r_dist_cal = r_dist_dyn * (r_dist_stat.inv() * r_g_n)
                return r_prox_cal, r_dist_cal

        r_prox_isb = R.from_matrix(_TRUE_ISB_ROTATIONS.get(prox_key, np.eye(3)))
        r_dist_isb = R.from_matrix(_TRUE_ISB_ROTATIONS.get(dist_key, np.eye(3)))
        return r_prox_dyn * r_prox_isb, r_dist_dyn * r_dist_isb

    def compute_knee_angles(self, side: Optional[str] = None) -> np.ndarray:
        """
        Computes 3D knee joint angles for the specified side ('l', 'r', or None for leading).

        Returns:
            Array of shape (N, 3) in degrees: [Flexion/Extension (+ Flex), Abduction/Adduction, Int/Ext Rotation].
        """
        target_side = side or self.leading_side
        prox_key = f"thigh_{target_side}"
        dist_key = f"shank_{target_side}"
        r_prox_cal, r_dist_cal = self._get_static_calibrated_rotations(prox_key, dist_key)
        q_rel = from_scipy_quat((r_prox_cal.inv() * r_dist_cal).as_quat())
        fs = float(self.trial[prox_key].fs)
        axis = estimate_hinge_axis(q_rel, fs)
        angles = decompose_hinge_swing_twist(q_rel, axis)
        # Uniform [+X Ant, +Y Sup, +Z Right]: knee flexion (shank toward -X) rotates about -Z
        angles[..., 0] = -angles[..., 0]
        return angles

    def compute_hip_angles(self, side: Optional[str] = None) -> np.ndarray:
        """
        Computes 3D hip joint angles (pelvis -> thigh) for the specified side.

        Returns:
            Array of shape (N, 3) in degrees: [Flexion/Extension (+ Flex), Abduction/Adduction, Int/Ext Rotation].
        """
        target_side = side or self.leading_side
        prox_key = "pelvis"
        dist_key = f"thigh_{target_side}"
        r_prox_cal, r_dist_cal = self._get_static_calibrated_rotations(prox_key, dist_key)
        angles = (r_prox_cal.inv() * r_dist_cal).as_euler("ZXY", degrees=True)
        if angles.ndim == 2 and angles.shape[0] > 1:
            angles = np.unwrap(angles, period=360.0, axis=0)
        return angles

    def compute_trunk_angles(self) -> np.ndarray:
        """
        Computes 3D spine/trunk angles relative to pelvis (pelvis -> trunk) using per-segment
        static upright calibration onto a shared gravity-aligned anatomical frame when `static_trial`
        is available, eliminating sacrum/sternum mounting-tilt crosstalk.

        Returns:
            Array of shape (N, 3) in degrees using clinical signs:
            [Flexion (+) / Extension (-), Lateral Bending (+ Right), Axial Torsion (+ Left)].
        """
        r_prox_cal, r_dist_cal = self._get_static_calibrated_rotations("pelvis", "trunk")
        angles = (r_prox_cal.inv() * r_dist_cal).as_euler("ZXY", degrees=True)
        if angles.ndim == 2 and angles.shape[0] > 1:
            angles = np.unwrap(angles, period=360.0, axis=0)
        angles[..., 0] = -angles[..., 0]
        return angles

    def compute_trunk_board_angles(self) -> np.ndarray:
        """
        Computes 3D trunk orientation relative to the snowboard (leading binding frame, shank_lead -> trunk).
        Measures global upper-body rotational anticipation / counter-rotation and whole-body angulation relative to the board.

        Returns:
            Array of shape (N, 3) in degrees: [Flexion/Extension (Z), Lateral Bending (X), Axial Torsion (Y)].
        """
        shank_key = f"shank_{self.leading_side}"
        return self._compute_joint_angles(shank_key, "trunk", sequence="zyx")

    def compute_leading_shank_tilt(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes the tilt, lateral edging roll, and sagittal forward pitch of the leading shank relative to gravity,
        using the athlete's static upright posture as zero-reference if available.
        """
        shank_key = f"shank_{self.leading_side}"
        if shank_key not in self.trial.sensors:
            raise KeyError(f"Missing leading shank sensor '{shank_key}'")

        q_shank = self.trial[shank_key].quat
        if q_shank is None:
            raise ValueError(f"Quaternions not available for '{shank_key}'")

        q_shank_static = None
        if self.static_trial is not None and shank_key in self.static_trial.sensors:
            qs = self.static_trial[shank_key].quat
            if qs is not None:
                q_shank_static = compute_mean_quaternion(qs)

        # Align to anatomical frame: +X Anterior, +Y Superior/Up, +Z Mediolateral Left
        q_shank_a = align_sensor_to_anatomical(q_shank, shank_key)
        q_stat_a = align_sensor_to_anatomical(q_shank_static, shank_key) if q_shank_static is not None else None

        return compute_gravity_tilt(
            q_shank_a,
            q_static_mean=q_stat_a,
            degrees=True,
            return_pitch=True,
            is_anatomical=True,
        )

    def process(self) -> JointKinematicsResult:
        """
        Processes all available joint kinematics for the trial.
        """
        time = None
        for s in self.trial.sensors.values():
            if s.time is not None:
                time = s.time
                break

        if time is None:
            raise ValueError("No time array found in trial sensors.")

        knee_angles = None
        hip_angles = None
        trunk_angles = None
        trunk_board_angles = None
        shank_tilt = None
        shank_roll = None
        shank_pitch = None

        try:
            knee_angles = self.compute_knee_angles(self.leading_side)
        except (KeyError, ValueError):
            pass

        try:
            hip_angles = self.compute_hip_angles(self.leading_side)
        except (KeyError, ValueError):
            pass

        try:
            trunk_angles = self.compute_trunk_angles()
        except (KeyError, ValueError):
            pass

        try:
            trunk_board_angles = self.compute_trunk_board_angles()
        except (KeyError, ValueError):
            pass

        try:
            shank_tilt, shank_roll, shank_pitch = self.compute_leading_shank_tilt()
        except (KeyError, ValueError):
            pass

        return JointKinematicsResult(
            time=time,
            knee_angles_deg=knee_angles,
            hip_angles_deg=hip_angles,
            trunk_angles_deg=trunk_angles,
            trunk_board_angles_deg=trunk_board_angles,
            shank_edging_roll_deg=shank_roll,
            shank_tilt_deg=shank_tilt,
            shank_pitch_deg=shank_pitch,
        )
