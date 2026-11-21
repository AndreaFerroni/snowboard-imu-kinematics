import os
import numpy as np
import pytest
from src.models import ImuReading, TrialData
from src.segmentation import (
    detect_turns_and_gates,
    dual_band_to_dataframe,
    extract_dual_band_turn_kinematics,
    turns_to_dataframe,
)

DATA_AVAILABLE = os.path.exists("data/raw/metadata/athletes_metadata.csv")


def test_butterworth_and_synthetic_segmentation():
    """Verify filter and 13-edge / 12-gate segmentation on a synthetic giant slalom signal."""
    fs = 128.0
    duration = 28.0
    t = np.arange(int(duration * fs)) / fs

    # Fundamental turn-pair frequency ~0.30 Hz + high-freq noise
    rng = np.random.default_rng(0)
    f_turn = 0.30
    wy = 2.0 * np.cos(2 * np.pi * f_turn * (t - 1.5)) + 0.4 * rng.standard_normal(len(t))
    # Mediolateral acc_z lags roll rate by quarter cycle (extremum near gate passage)
    az = -4.0 * np.sin(2 * np.pi * f_turn * (t - 1.5)) + 0.8 * rng.standard_normal(len(t))

    acc = np.column_stack([np.full_like(t, -9.81), np.zeros_like(t), az])
    gyr = np.column_stack([np.zeros_like(t), wy, np.zeros_like(t)])

    shank = ImuReading(sensor_id="shank_l", fs=fs, time=t, acc=acc, gyr=gyr)
    trial = TrialData(trial_name="synthetic_run", athlete_id="synth_01", sensors={"shank_l": shank})

    turns, edges, gates = detect_turns_and_gates(trial, stance="regular", cutoff_hz=1.0)
    assert len(edges) == 13
    assert len(gates) == 12
    assert len(turns) == 12
    assert turns[0].turn_type == "backside"
    assert turns[1].turn_type == "frontside"

    df = turns_to_dataframe(turns)
    assert len(df) == 12
    assert (df["duration"] > 0).all()


def test_dual_band_pca_kinematics_synthetic():
    """Verify Dual-Band PCA separates fast 2.5 Hz edge snap on v1 and 15 Hz chatter on v3."""
    fs = 200.0
    duration = 28.0
    t = np.arange(int(duration * fs)) / fs

    f_turn = 0.30
    # Primary roll motion on Y with a 2.4 Hz fast edge-switch harmonic
    wy = 2.0 * np.cos(2 * np.pi * f_turn * (t - 1.5)) + 0.7 * np.cos(2 * np.pi * 2.4 * (t - 1.5))
    # Secondary yaw/steering motion on X at turn frequency
    wx = 0.7 * np.sin(2 * np.pi * f_turn * (t - 1.5))
    # Orthogonal high-frequency chatter at 15 Hz on Z axis
    wz = 0.8 * np.sin(2 * np.pi * 15.0 * t)
    az = -4.0 * np.sin(2 * np.pi * f_turn * (t - 1.5))

    acc = np.column_stack([np.full_like(t, -9.81), np.zeros_like(t), az])
    gyr = np.column_stack([wx, wy, wz])

    shank = ImuReading(sensor_id="shank_l", fs=fs, time=t, acc=acc, gyr=gyr)
    trial = TrialData(trial_name="synthetic_db", athlete_id="synth_02", sensors={"shank_l": shank})

    feats = extract_dual_band_turn_kinematics(trial, stance="regular")
    assert len(feats) == 12
    df = dual_band_to_dataframe(feats)
    assert (df["peak_roll_hf_rad_s"] > df["peak_roll_macro_rad_s"]).all()
    assert (df["underestimation_pct"] > 10.0).all()
    assert (df["chatter_v3_rms_rad_s"] > 0.3).all()
    assert (df["edge_jerk_rad_s2"] > 10.0).all()


@pytest.mark.skipif(not DATA_AVAILABLE, reason="Local raw HDF5 dataset not present")
def test_detect_turns_on_opal_trial():
    from src.loader import DataLoader

    loader = DataLoader("data")
    ath = loader.load_athlete("atleta_01")
    trial = ath.trials["discesa_1"]
    turns, edges, gates = detect_turns_and_gates(trial, stance=ath.stance)

    assert len(edges) == 13
    assert len(gates) == 12
    assert len(turns) == 12

    feats = extract_dual_band_turn_kinematics(trial, stance=ath.stance)
    assert len(feats) == 12
    df = dual_band_to_dataframe(feats)
    assert (df["peak_roll_hf_rad_s"] >= df["peak_roll_macro_rad_s"]).all()
    assert df["v1_explained_var_pct"].iloc[0] > 70.0

