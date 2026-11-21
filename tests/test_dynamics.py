"""Unit tests for src/dynamics.py (world acceleration, centripetal mechanics & CoM velocity)."""

from pathlib import Path
import numpy as np
import pytest

from src.dynamics import BodyDynamics, GRAVITY_MS2
from src.kinematics import JointKinematics
from src.loader import DataLoader
from src.models import ImuReading, TrialData
from src.segmentation import TurnSegment, detect_turns

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_AVAILABLE = (DATA_DIR / "raw" / "metadata" / "trials_index.csv").exists()


def test_centripetal_carving_synthetic():
    """Verify exact recovery of centripetal speed v = a_horiz / omega_yaw and turn radius R."""
    fs = 200.0
    n = 400
    t = np.arange(n) / fs

    # Pure circular carving turn: v = 15 m/s (54 km/h), R = 15 m -> omega = 1.0 rad/s, a_c = 15 m/s^2
    omega = 1.0
    a_c = 15.0
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    acc = np.tile([a_c, 0.0, GRAVITY_MS2], (n, 1))
    gyr = np.tile([0.0, 0.0, omega], (n, 1))

    imu = ImuReading(sensor_id="pelvis", fs=fs, time=t, acc=acc, gyr=gyr, quat=quat)
    shank = ImuReading(sensor_id="shank_l", fs=fs, time=t, acc=acc, gyr=gyr, quat=quat)
    trial = TrialData(
        trial_name="synthetic_carve",
        athlete_id="test_ath",
        sensors={"pelvis": imu, "shank_l": shank},
    )
    turns = [
        TurnSegment(
            turn_index=1,
            start_sample=0,
            gate_sample=200,
            end_sample=399,
            start_time=0.0,
            gate_time=1.0,
            end_time=2.0,
            turn_type="frontside",
            t1_entry=1.0,
            t2_exit=1.0,
            duration=2.0,
            peak_roll_rate=0.0,
            peak_acc_z=0.0,
        )
    ]

    dyn = BodyDynamics(trial, stance="regular").process(turns=turns)
    cos18 = np.cos(np.deg2rad(18.0))
    assert np.isclose(dyn.v_centripetal_gates_kmh[0], 54.0 * cos18, atol=0.5)
    assert np.isclose(dyn.turn_radius_gates_m[0], 15.0 * (cos18 ** 2), atol=0.5)
    assert np.isclose(np.mean(dyn.g_load), np.hypot(a_c, GRAVITY_MS2) / GRAVITY_MS2, atol=0.05)


@pytest.mark.skipif(not DATA_AVAILABLE, reason="Local OPAL dataset under data/ not present")
def test_real_opal_dynamics_pro_vs_amateur():
    """Verify physically realistic World Cup Pro vs Amateur speeds and repaired atleta_04 kinematics."""
    loader = DataLoader(str(DATA_DIR))

    pro = loader.load_athlete("atleta_01")
    ama = loader.load_athlete("atleta_06")
    ath04 = loader.load_athlete("atleta_04")

    tr_pro = pro["discesa_1"]
    kin_pro = JointKinematics(tr_pro, stance=pro.stance, static_trial=pro["statica"]).process()
    turns_pro = detect_turns(tr_pro, stance=pro.stance)
    dyn_pro = BodyDynamics(tr_pro, stance=pro.stance).process(
        turns=turns_pro, edging_roll_deg=kin_pro.shank_edging_roll_deg
    )

    tr_ama = ama["discesa_1"]
    kin_ama = JointKinematics(tr_ama, stance=ama.stance, static_trial=ama["statica"]).process()
    turns_ama = detect_turns(tr_ama, stance=ama.stance)
    dyn_ama = BodyDynamics(tr_ama, stance=ama.stance).process(
        turns=turns_ama, edging_roll_deg=kin_ama.shank_edging_roll_deg
    )

    # Verify atleta_04 thigh_r gyro-bias repair eliminates the +1400 deg wraparound
    kin_04 = JointKinematics(ath04["discesa_2"], stance=ath04.stance, static_trial=ath04["statica"]).process()
    assert np.max(np.abs(kin_04.knee_angles_deg[:, 0])) < 110.0

    # Pro should be noticeably faster than Amateur and within realistic PGS bounds
    assert 40.0 <= dyn_pro.v_base_kmh <= 65.0
    assert 25.0 <= dyn_ama.v_base_kmh <= 42.0
    assert dyn_pro.v_base_kmh > dyn_ama.v_base_kmh + 8.0
    assert np.all(np.isfinite(dyn_pro.v_com_kmh))
    assert np.all(np.isfinite(dyn_pro.a_world_ms2))
