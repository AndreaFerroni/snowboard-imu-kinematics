"""Unit tests for src/dead_reckoning.py (synthetic and OPAL inertial trajectories)."""

from pathlib import Path
import numpy as np
import pytest

from src.dead_reckoning import InertialDeadReckoner
from src.dynamics import BodyDynamics, GRAVITY_MS2
from src.kinematics import JointKinematics
from src.loader import DataLoader
from src.models import ImuReading, TrialData
from src.segmentation import detect_turns

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_AVAILABLE = (DATA_DIR / "raw" / "metadata" / "trials_index.csv").exists()


def test_dead_reckoning_synthetic_slalom():
    """Verify monotonic downhill progression and bounded lateral oscillations without data/."""
    fs = 128.0
    duration = 28.0
    t = np.arange(int(duration * fs)) / fs
    f_turn = 0.30

    wy = 2.0 * np.cos(2.0 * np.pi * f_turn * (t - 1.5))
    az = -4.0 * np.sin(2.0 * np.pi * f_turn * (t - 1.5))
    omega_z = 1.4 * np.sin(2.0 * np.pi * f_turn * (t - 1.5))

    acc_shank = np.column_stack([np.full_like(t, -GRAVITY_MS2), np.zeros_like(t), az])
    gyr_shank = np.column_stack([np.zeros_like(t), wy, np.zeros_like(t)])
    acc_pelvis = np.column_stack([-az, np.zeros_like(t), np.full_like(t, GRAVITY_MS2)])
    gyr_pelvis = np.column_stack([np.zeros_like(t), wy, omega_z])
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (len(t), 1))

    trial = TrialData(
        trial_name="synthetic_slalom",
        athlete_id="synth_01",
        sensors={
            "shank_l": ImuReading(sensor_id="shank_l", fs=fs, time=t, acc=acc_shank, gyr=gyr_shank, quat=quat),
            "pelvis": ImuReading(sensor_id="pelvis", fs=fs, time=t, acc=acc_pelvis, gyr=gyr_pelvis, quat=quat),
        },
    )
    turns = detect_turns(trial, stance="regular")
    dyn = BodyDynamics(trial, stance="regular").process(turns=turns)
    dr = InertialDeadReckoner(fs=fs).process(dyn, turns=turns)

    assert len(turns) == 12
    assert dr.x_piste_m[-1] > 150.0
    assert np.all(np.diff(dr.x_piste_m) >= 0.0)
    assert np.max(np.abs(dr.z_piste_m)) < 10.0
    assert np.isfinite(dr.slip_rms_deg)
    assert np.isfinite(dr.estimated_slope_deg)


@pytest.mark.skipif(not DATA_AVAILABLE, reason="Local OPAL dataset under data/ not present")
def test_real_dead_reckoning_pro_vs_amateur():
    """Verify real inertial Dead Reckoning trajectory bounds and lower Pro slip angle."""
    loader = DataLoader(str(DATA_DIR))

    pro = loader.load_athlete("atleta_01")
    ama = loader.load_athlete("atleta_05")

    tr_pro = pro["discesa_1"]
    turns_pro = detect_turns(tr_pro, stance=pro.stance)
    kin_pro = JointKinematics(tr_pro, stance=pro.stance, static_trial=pro["statica"]).process()
    dyn_pro = BodyDynamics(tr_pro, stance=pro.stance).process(
        turns=turns_pro, edging_roll_deg=kin_pro.shank_edging_roll_deg
    )
    dr_pro = InertialDeadReckoner(fs=tr_pro.sensors["pelvis"].fs).process(
        dyn_pro, turns=turns_pro, edging_roll_deg=kin_pro.shank_edging_roll_deg
    )

    tr_ama = ama["discesa_1"]
    turns_ama = detect_turns(tr_ama, stance=ama.stance)
    kin_ama = JointKinematics(tr_ama, stance=ama.stance, static_trial=ama["statica"]).process()
    dyn_ama = BodyDynamics(tr_ama, stance=ama.stance).process(
        turns=turns_ama, edging_roll_deg=kin_ama.shank_edging_roll_deg
    )
    dr_ama = InertialDeadReckoner(fs=tr_ama.sensors["pelvis"].fs).process(
        dyn_ama, turns=turns_ama, edging_roll_deg=kin_ama.shank_edging_roll_deg
    )

    assert dr_pro.x_piste_m[-1] > 150.0
    assert np.all(np.diff(dr_pro.x_piste_m) >= 0.0)
    assert 1.0 < np.max(np.abs(dr_pro.z_piste_m)) < 8.0
    # Pro carves on rails (smaller slip angle RMS than skidding amateur)
    assert dr_pro.slip_rms_deg < dr_ama.slip_rms_deg - 5.0
