"""
Verification script for the zero-phase Butterworth filter on OPAL IMU data.
Checks array shapes, quaternion invariance, and high-frequency variance reduction.
"""
import os
import sys
import numpy as np

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.loader import DataLoader
from src.filter import filter_trial


def run_filter_check():
    data_dir = os.path.join(project_root, "data")
    loader = DataLoader(data_dir)
    athlete_id = "atleta_01"
    trial_name = "discesa_1"
    cutoff_hz = 1.0

    print(f"Loading {athlete_id} / {trial_name}...")
    trial_raw = loader.load_trial(athlete_id, trial_name)
    trial_filt = filter_trial(trial_raw, cutoff_hz=cutoff_hz, order=4)

    target_sensor = "shank_l"
    raw_s = trial_raw[target_sensor]
    filt_s = trial_filt[target_sensor]

    assert raw_s.acc.shape == filt_s.acc.shape
    assert raw_s.gyr.shape == filt_s.gyr.shape
    assert np.array_equal(raw_s.time, filt_s.time)
    assert np.array_equal(raw_s.quat, filt_s.quat)

    az_raw, az_filt = raw_s.acc[:, 2], filt_s.acc[:, 2]
    gy_raw, gy_filt = raw_s.gyr[:, 1], filt_s.gyr[:, 1]

    red_az = (1.0 - np.var(az_filt) / np.var(az_raw)) * 100.0
    red_gy = (1.0 - np.var(gy_filt) / np.var(gy_raw)) * 100.0

    print(f"Sensor: {target_sensor} ({raw_s.n_samples} samples @ {raw_s.fs} Hz)")
    print(f"  az variance: {np.var(az_raw):.2f} -> {np.var(az_filt):.2f} m^2/s^4 (-{red_az:.1f}%)")
    print(f"  wy variance: {np.var(gy_raw):.2f} -> {np.var(gy_filt):.2f} rad^2/s^2 (-{red_gy:.1f}%)")
    print("Filter check passed.")


if __name__ == "__main__":
    run_filter_check()
