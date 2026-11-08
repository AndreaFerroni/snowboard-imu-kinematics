import numpy as np
from scipy import signal
from src.models import ImuReading, TrialData


def butterworth_lowpass(
    data: np.ndarray, 
    cutoff_hz: float, 
    fs: float, 
    order: int = 4
) -> np.ndarray:
    """
    Applies a zero-phase low-pass Butterworth filter along axis 0.

    Args:
        data: Input signal array of shape (N, ...)
        cutoff_hz: Filter cut-off frequency in Hz.
        fs: Sampling frequency in Hz.
        order: Filter order (default 4).

    Returns:
        Filtered array with identical shape.
    """
    # 1. Calculate b, a coefficients with signal.butter
    b, a = signal.butter(order, cutoff_hz, fs=fs, btype="low", analog=False,output="ba")
    # 2. Apply filtfilt on data along axis=0
    filtered_data = signal.filtfilt(b, a, data, axis=0)
    # 3. Return the filtered data
    return filtered_data


def filter_imu_reading(
    reading: ImuReading, 
    cutoff_hz: float, 
    order: int = 4
) -> ImuReading:
    """
    Returns a new ImuReading with filtered acc and gyr, preserving raw quat and time.
    """
    fs = reading.fs
    filtered_acc = (
        butterworth_lowpass(reading.acc, cutoff_hz, fs, order) 
        if reading.acc is not None else None
    )
    filtered_gyr = (
        butterworth_lowpass(reading.gyr, cutoff_hz, fs, order) 
        if reading.gyr is not None else None
    )
    return ImuReading(
        sensor_id=reading.sensor_id,
        fs=fs,
        time=reading.time,
        acc=filtered_acc,
        gyr=filtered_gyr,
        quat=reading.quat,
        mag=reading.mag
    )


def filter_trial(
    trial: TrialData, 
    cutoff_hz: float, 
    order: int = 4
) -> TrialData:
    """
    Filters all active sensors in a TrialData instance, returning a new TrialData.
    """
    filtered_sensors = {}
    for sensor_name, sensor_data in trial.sensors.items():
        filtered_sensor = filter_imu_reading(sensor_data, cutoff_hz, order)
        filtered_sensors[sensor_name] = filtered_sensor
    return TrialData(
        trial_name=trial.trial_name,
        athlete_id=trial.athlete_id,
        sensors=filtered_sensors,
        video_gates=trial.video_gates,
        video_edges=trial.video_edges
    )