"""
Data models for IMU telemetry and biomechanical recordings.
"""
from dataclasses import dataclass, field
from typing import Optional, Dict, Literal
import numpy as np


@dataclass
class ImuReading:
    """
    Represents a full time-series recording from a single IMU sensor.

    Attributes:
        sensor_id: Identifier or body placement of the sensor (e.g. 'shank_r' or 's00681').
        fs: Sampling frequency in Hertz.
        time: 1D timestamp array in seconds (shape: [N]).
        quat: Orientation quaternions (shape: [N, 4], convention [w, x, y, z] or [x, y, z, w]). Optional.
        acc: Linear accelerations in m/s^2 (shape: [N, 3]). Optional.
        gyr: Angular velocities in rad/s or deg/s (shape: [N, 3]). Optional.
        mag: Calibrated magnetic field vector (shape: [N, 3]). Optional.
    """

    sensor_id: str
    fs: float
    time: np.ndarray
    quat: Optional[np.ndarray] = None
    acc: Optional[np.ndarray] = None
    gyr: Optional[np.ndarray] = None
    mag: Optional[np.ndarray] = None

    def __post_init__(self):
        """Validates that all populated arrays match the time array length."""
        if self.time is None:
            raise ValueError("time array must be provided.")

        n_samples = len(self.time)
        for f in ("quat", "acc", "gyr", "mag"):
            arr = getattr(self, f, None)
            if arr is not None and len(arr) != n_samples:
                raise ValueError(f"Array {f} must have length {n_samples}, got {len(arr)}")

    @property
    def n_samples(self) -> int:
        """Returns the number of samples in the time series."""
        return len(self.time)

    @property
    def duration(self) -> float:
        """Returns the total duration in seconds."""
        return float(self.time[-1] - self.time[0])

    @property
    def has_raw_dynamics(self) -> bool:
        """Returns True if both accelerometer and gyroscope streams are present."""
        return self.acc is not None and self.gyr is not None


@dataclass
class TrialData:
    """
    Represents a synchronized multi-sensor recording trial (e.g., a race run or static calibration).

    Attributes:
        trial_name: Name of the trial segment (e.g. 'discesa_1', 'statica', 'fe_dx').
        athlete_id: Standardized athlete identifier (e.g. 'atleta_01').
        sensors: Dictionary mapping sensor placement name to its ImuReading instance.
    """

    trial_name: str
    athlete_id: Optional[str] = None
    sensors: Dict[str, ImuReading] = field(default_factory=dict)
    video_gates: Optional[np.ndarray] = None
    video_edges: Optional[np.ndarray] = None

    def __getitem__(self, sensor_key: str) -> ImuReading:
        """Allows dictionary-like access: trial['shank_r'] instead of trial.sensors['shank_r']."""
        return self.sensors[sensor_key]

    def __len__(self) -> int:
        """Returns the number of active sensors in the trial."""
        return len(self.sensors)

    @property
    def sensor_names(self) -> list[str]:
        """Returns the list of active sensor names."""
        return list(self.sensors.keys())

    def add_sensor(self, sensor: ImuReading) -> None:
        """Adds or updates an IMU sensor stream in the trial."""
        self.sensors[sensor.sensor_id] = sensor


@dataclass
class Athlete:
    """
    Represents an athlete subject with demographic metadata and all recorded trials.

    Attributes:
        athlete_id: Standardized identifier (e.g. 'atleta_01').
        category: 'agonista' (World Cup Pro) or 'amatore'.
        sex: 'M' or 'F'.
        age_years: Age at acquisition date.
        height_m: Height in meters.
        weight_kg: Body mass in kilograms.
        stance: 'regular' or 'goofy'.
        trials: Dictionary mapping trial name to its TrialData instance.
    """

    athlete_id: str
    category: Literal["agonista", "amatore"]
    sex: Literal["M", "F"]
    age_years: int
    height_m: float
    weight_kg: float
    stance: Literal["regular", "goofy"]
    trials: Dict[str, TrialData] = field(default_factory=dict)
    shank_length_cm: Optional[float] = None
    thigh_length_cm: Optional[float] = None
    trunk_length_cm: Optional[float] = None
    head_length_cm: Optional[float] = None
    binding_distance_cm: Optional[float] = None
    imu_distances_cm: Dict[str, float] = field(default_factory=dict)

    def __getitem__(self, trial_name: str) -> TrialData:
        """Allows dictionary-like access: athlete['discesa_1'] instead of athlete.trials['discesa_1']."""
        return self.trials[trial_name]

    @property
    def names(self) -> list[str]:
        """Returns the list of available trial names."""
        return list(self.trials.keys())

    def __len__(self) -> int:
        return len(self.trials)

    def add_trial(self, trial: TrialData) -> None:
        """Adds or updates a trial for this athlete."""
        if trial.athlete_id is None:
            trial.athlete_id = self.athlete_id
        self.trials[trial.trial_name] = trial