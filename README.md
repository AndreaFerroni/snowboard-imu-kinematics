# Snowboard Telemetry & Constrained Dead Reckoning

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/Status-Active%20Development-success.svg)]()
[![Domain](https://img.shields.io/badge/Domain-Biomechanics%20%26%20Telemetry-orange.svg)]()

A modular Python framework for inertial telemetry processing, 3D kinematic analysis, and trajectory reconstruction of alpine giant slalom snowboarding trials captured on-snow at the Val Senales glacier.

---

## Overview

This project benchmarks **World Cup professional snowboarders** against **skilled amateurs** using synchronized body-worn Inertial Measurement Units (IMUs). The codebase provides:

- **Ingestion & Metadata Synchronization**: Unifies demographic data, sensor placement mappings, and multi-sensor recordings (APDM Opal `.h5` and Cometa `.c3d`).
- **Domain Modeling**: Strongly typed Python dataclasses representing individual IMU streams, synchronized multi-sensor trials, and athletes.
- **Biomechanical Pipeline**: Filtering (zero-phase Butterworth), joint kinematics, turn phase segmentation, and constrained dead reckoning.

---

## Sensor Systems & Protocols

| System | Native $f_s$ | Target $f_s$ | Format | IMUs / Subject | Cohort |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **APDM Opal** | 128 Hz | 128 Hz | HDF5 (`.h5`) | 4 or 7 IMUs | `atleta_01` – `atleta_06` |
| **Cometa Wave Track** | 2000 Hz | 285 Hz | C3D (`.c3d`) | 8 IMUs | `atleta_07` – `atleta_12` |

- **Full Bilateral (7 IMUs)**: Pelvis, trunk, bilateral thighs, bilateral shanks, and snowboard/boot attachment.
- **Unilateral Streamlined (4 IMUs)**: Pelvis, trunk, dominant thigh, and dominant shank.
- **Full Kinematic Chain (8 IMUs)**: Pelvis, upper trunk, bilateral thighs, shanks, and feet/boots.

---

## Project Structure

```text
.
├── data/
│   └── raw/
│       ├── metadata/              # athletes_metadata, trials_index, sensors_mapping
│       ├── opal/                  # APDM Opal HDF5 recordings (.h5)
│       └── cometa/                # Cometa Wave Track C3D recordings (.c3d)
├── src/
│   ├── models.py                  # Domain models (Athlete, TrialData, ImuReading)
│   ├── loader.py                  # HDF5/C3D ingestion and slicing
│   ├── filters.py                 # Resampling and zero-phase Butterworth filtering
│   ├── kinematics.py              # Quaternion math and joint decomposition
│   └── segmentation.py            # Turn phase extraction and edge transitions
├── tests/                         # Unit and integration tests
├── requirements.txt               # Project dependencies
└── README.md
```

---

## Quickstart

### 1. Installation

Clone the repository and install the required dependencies:

```bash
git clone <repo-url>
cd "Progetto 1 — Snowboard World Cup Telemetry & Dead Reckoning"
pip install -r requirements.txt
```

### 2. Loading Athlete & Trial Data

```python
from src.loader import DataLoader

# Initialize loader pointing to the data directory
loader = DataLoader(data_root="data")

# Load athlete along with demographic metadata and all recorded trials
athlete = loader.load_athlete("atleta_01")
print(f"Athlete: {athlete.athlete_id} | Category: {athlete.category} | Stance: {athlete.stance}")
print(f"Available trials: {athlete.names}")

# Access a specific trial (e.g. giant slalom descent run)
trial = athlete["discesa_1"]
print(f"Trial '{trial.trial_name}' contains sensors: {trial.sensor_names}")

# Inspect sensor streams
trunk_imu = trial["trunk"]
print(f"Trunk IMU: {trunk_imu.n_samples} samples at {trunk_imu.fs} Hz ({trunk_imu.duration:.2f} s)")
print(f"Acceleration shape: {trunk_imu.acc.shape}")  # (N, 3)
print(f"Quaternion shape:   {trunk_imu.quat.shape}") # (N, 4)
```

---

## Data Encapsulation Hierarchy

The pipeline abstracts low-level binary data into an intuitive, nested object model mirroring the experimental structure:

```text
Athlete (e.g. "atleta_01")
│── Demographics & Biometrics (category, sex, age, height, weight, stance)
└── trials: Dict[str, TrialData]
    │
    ├── athlete["statica"]    ──> TrialData (Static Calibration)
    ├── athlete["fe_dx"]      ──> TrialData (Flexion / Extension Baseline)
    └── athlete["discesa_1"]  ──> TrialData (Giant Slalom Descent Run)
        │── trial_name: "discesa_1"
        │── athlete_id: "atleta_01"
        └── sensors: Dict[str, ImuReading]
            │
            ├── trial["trunk"]    ──> ImuReading (Lower/Upper Trunk)
            ├── trial["pelvis"]   ──> ImuReading (Sacrum/C7)
            ├── trial["thigh_r"]  ──> ImuReading (Right Thigh)
            └── trial["shank_r"]  ──> ImuReading (Right Shank)
                │── sensor_id: "shank_r"
                │── fs: 128.0 Hz (Opal) or 285.0 Hz (Cometa)
                │── time: ndarray (N,)    [timestamps in seconds]
                │── acc:  ndarray (N, 3)  [calibrated acceleration: ax, ay, az]
                │── gyr:  ndarray (N, 3)  [angular velocity: gx, gy, gz]
                └── quat: ndarray (N, 4)  [unit quaternions: q0, q1, q2, q3]
```

### Domain Models Reference

- **`Athlete`**: Top-level entity representing a subject. Stores demographic and anthropometric parameters (`category`, `sex`, `age_years`, `height_m`, `weight_kg`, `stance`) and indexes all acquired trials via dictionary access (`athlete["discesa_1"]`).
- **`TrialData`**: Container for a synchronized multi-sensor trial segment (e.g. static calibration, functional movement, or race run). Allows dictionary-like access to body segments (`trial["trunk"]`) and provides convenience properties like `sensor_names`.
- **`ImuReading`**: Encapsulates continuous time-series arrays for a single anatomical sensor. Exposes kinematic properties such as `duration`, `n_samples`, and `has_raw_dynamics`.

---

## License

Internal research project. All athlete datasets are strictly anonymized in compliance with data protection policies.
