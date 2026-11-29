# Snowboard World Cup Telemetry & Inertial Dead Reckoning

[![CI](https://github.com/AndreaFerroni/snowboard-imu-kinematics/actions/workflows/ci.yml/badge.svg)](https://github.com/AndreaFerroni/snowboard-imu-kinematics/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-19%20passed%20(12%20synthetic%20%2B%207%20OPAL)-success.svg)](tests/)
[![Architecture](https://img.shields.io/badge/Kinematics-MEKF%20%2B%20Functional%20Hinge-2ea043.svg)](docs/03_joint_kinematics_and_mekf.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Domain](https://img.shields.io/badge/Domain-Inertial%20Biomechanics-orange.svg)

> **[Live Interactive 3D Telemetry Demo](https://andreaferroni.github.io/demos/snowboard-3d.html)** · **[Portfolio Hub](https://andreaferroni.github.io/)**

This project reconstructs 3D joint angles, carving loads, and slalom trajectories from 128 Hz wearable IMUs recorded on the Val Senales glacier. The dataset covers 6 APDM Opal riders (3 World Cup professionals and 3 skilled amateurs) across 13 timed Parallel Giant Slalom (PGS) descents.

![3D Kinematic Mannequin Preview](docs/assets/mannequin_3d_preview.gif)

> **Key Results (Pro vs. Amateur):** World Cup Pros complete faster turns (`1.72 s` vs. `2.46 s`), reach higher turn-apex G-loads (`2.65 G` vs. `2.03 G`) at lower yaw angular velocity (`1.78` vs. `2.16 rad/s`), and show smaller inertial slip angles (`16.8°` vs. `25.9°`).

> **Data Privacy & Public Demo:** Raw glacier acquisitions (`data/` — `.h5`, `.c3d`, high-speed videos, and metadata CSVs) and the full 6-athlete HTML viewer (`docs/assets/snowboard_mannequin_3d.html`) stay local and git-ignored under athlete privacy agreements. An anonymized 2-run 3D viewer ([`docs/assets/mannequin_demo_3d.html`](docs/assets/mannequin_demo_3d.html)) lets anyone inspect one Pro run and one Amateur run with nominal body dimensions.

---

## Scope & Limitations (Read First)

- **Sample Size (`N = 6` athletes):** The 13 OPAL runs come from 3 Pros and 3 Amateurs. Both turn-level tests (`N = 137` / `N = 156` turns) and run-level tests (`N = 13` runs for RMS slip) treat repeated trials from the same riders as independent observations, so small `p`-values reflect within-cohort consistency rather than population-level independence.
- **No Optical Knee Ground Truth or RTK-GPS:** Edge-switch timing (`E_k`) was validated against 250 fps Kinovea video (`96.4 ms` MAE across video runs), and gate crossings (`G_k`) matched optical crossings within `+63 ms` Backside / `+110 ms` Frontside on `atleta_03`. By contrast, knee angles (no Vicon system on snow), downhill speed, and dead-reckoned slip angles lack external ground truth.
- **Standalone `OrientationEKF`:** [`src/orientation_ekf.py`](src/orientation_ekf.py) is a from-scratch 6-state MEKF benchmark evaluated against factory APDM Opal quaternions (`notebooks/07`). Runtime [`JointKinematics`](src/kinematics.py) uses factory 9-DoF Opal quaternions on healthy sensors and triggers high-G-gated 9-DoF `OrientationEKF` recovery when valid magnetometer data is present (with bias-compensated 6-DoF `acc + gyr` fallback when magnetometer data is absent) when static tests fail.

---

## How the Pipeline Works

```mermaid
flowchart LR
    RAW["128 Hz Multi-IMU Telemetry<br/>(Shank, Thigh, Pelvis, Trunk)<br/>+ Anthropometry CSV"] --> S1["1. Spectral Analysis<br/>& Butterworth Filter<br/>(fc = 1.0 Hz filtfilt)"]
    RAW -.->|"Standalone Benchmark"| S3A["OrientationEKF (6-State MEKF on SO(3))<br/>Gravity Gating + Gyro Bias"]
    S1 --> S2["2. Quaternion Roll (1.0 Hz)<br/>+ Dual-Band PCA (1.5 Hz)<br/>(13 Ek Switches, 12 Gk Gates)"]
    S2 --> S3B["3. 3D Joint Kinematics<br/>Opal Quats / Fault Recovery<br/>+ Functional Knee PCA & ISB"]
    S3B --> S4["4. BodyDynamics & High-Pass<br/>Dead Reckoning (v_CoM, Slip β)"]
```

### 1. Sensor Selection & Low-Pass Filtering ([`src/filter.py`](src/filter.py), [`docs/01`](docs/01_spectral_analysis_and_filtering.md))
- **Problem:** On packed glacier ice, shin IMUs record 5–45 Hz chatter vibration over the slow 0.25–0.40 Hz full turn cycle (with its second harmonic below 1.0 Hz). Upper-body sensors look smoother, but knee and hip joints damp roll amplitude by more than 50% and add phase lag; in addition, 3 of the 6 riders wore only 4 IMUs with no rear-leg sensor.
- **Method:** Hard-shell alpine boots couple the front shin rigidly to the front binding, making the leading shank (`shank_l` Regular, `shank_r` Goofy) the best common reference. Welch PSD shows 68–75% of leading-shank roll energy lies below 1.0 Hz, so `ω_y` and `a_z` are filtered with a 4th-order zero-phase Butterworth filter (`filtfilt` at `1.0 Hz`).
- **Result:** Ice chatter is stripped without phase delay against 250 fps Kinovea video markers.

![Sensor Placement and Leading Shank Selection](docs/assets/fig00_sensor_placement_and_shank_selection.png)

### 2. Turn Segmentation & Binding Alignment ([`src/segmentation.py`](src/segmentation.py), [`docs/02`](docs/02_turn_segmentation_and_biomechanics.md))
- **Problem:** Reading edge switches directly from raw tibial `ω_y` failed on Goofy riders (`σ = 0.88 s` turn zig-zag) because PGS bindings sit angled forward at 45°–55° and project roll across sensor axes.
- **Method:** `detect_turns_and_gates()` computes board roll directly from 3D quaternions (`compute_gravity_tilt` filtered at `1.0 Hz`), aligns polarity with `gyr_y`, and selects the alternating `expected_edges=13` race sequence with gates `G1–G12` inside `[25%, 75%]` intervals. Separately, `extract_dual_band_turn_kinematics()` applies 3D PCA on `1.5 Hz` angular velocity to measure wider-band steering rates and high-frequency chatter.
- **Result:** Goofy duration scatter drops from `σ = 0.88 s` to `σ = 0.28 s`, achieving `96.4 ms` edge-switch MAE against 250 fps video. Entry lateral jerk (`|da_z/dt|` in `T1`) is 40.5% higher in Pros (`p = 3.30e-4`), consistent with loading the board early above the fall line for faster gate exit (`T2`), while within-skill checks show that unstratified Regular-vs.-Goofy gaps were Simpson's Paradox.

![PCA Turn Segmentation Comparison](docs/assets/fig07_segmentation_comparison_atleta02.png)

### 3. 3D Joint Angles & Attitude Filtering ([`src/orientation_ekf.py`](src/orientation_ekf.py), [`src/kinematics.py`](src/kinematics.py), [`docs/03`](docs/03_joint_kinematics_and_mekf.md))
- **Sensor Fault Recovery & Standalone MEKF:** On `atleta_04`, a `+1.81 rad/s` gyro bias caused `thigh_r`'s factory quaternion to diverge continuously. `_get_healthy_quat()` flags pods with static gyro bias above `0.15 rad/s` or static tilt error above `15°` and repairs them via high-G-gated 9-DoF `OrientationEKF` when valid magnetometer data is present (`acc_gate_ms2=0.6`, preserving Magnetic North alignment without forced `t=0` yaw override), falling back to bias-corrected 6-DoF `acc + gyr` complementary reconstruction (`reconstruct_quat_from_acc_gyr`) if magnetometer data is absent. In parallel, `OrientationEKF` benchmarks a custom 6-state MEKF on `SO(3)` against healthy APDM Opal quaternions, disabling gravity updates during the 57.9% of turns above `±2.5 m/s²` (`~1.25 G`) and cutting median pelvis error from `77.6°` (6-DoF expected yaw drift) to `9.9°` (9-DoF).
- **Functional Knee Hinge & Unified ISB Alignment:** Because rotated leg straps cause Cardan crosstalk and OPAL leg pods sit mirrored between left and right limbs, `estimate_hinge_axis()` finds the dominant rotation axis from the fastest 50% of `ω_rel` via 3×3 PCA constrained within a `20°` cone around `+Z_A` (`max_tilt_deg=20.0`), avoiding longitudinal yaw drift while isolating pure knee flexion (`decompose_hinge_swing_twist`). Uniform anatomical bases (`_TRUE_ISB_ROTATIONS`: `[+X Ant, +Y Sup, +Z Right]`) and per-segment static calibration onto a shared pelvis-anchored neutral frame `R_G^N` ensure consistent clinical signs across both Regular and Goofy stances for knee, hip, and trunk angles, while the 3D viewer anchors ankle/knee posture on each athlete's measured `statica` stance (`static_ankle_deg` in `[10°, 28°]`, `static_knee_deg` in `[15°, 32°]`).
- **Rejected Alternatives:** We retired an open-chain Denavit-Hartenberg UKF (both feet sit locked to one flexing board under 2+ G loads without ZUPT pauses) and rejected Seel's (2014) 2D accelerometer-angle fusion (centripetal zero-crossings cause 360° `atan2` wraps).

![Knee Kinematics and Edging Roll](docs/assets/fig05_knee_kinematics_and_edging.png)

### 4. Speed, G-Load & Dead Reckoning ([`src/dynamics.py`](src/dynamics.py), [`src/dead_reckoning.py`](src/dead_reckoning.py), [`docs/04`](docs/04_carving_dynamics_and_dead_reckoning.md))
- **Carving Dynamics (`src/dynamics.py`):** To avoid division-by-zero when `ω_yaw` crosses zero, `BodyDynamics` integrates centripetal metrics over `[25%, 75%]` turn windows and blends `0.60 * v_cadence + 0.40 * v_centripetal` (`[7.5, 18.0] m/s`, using `22.5 m` PGS arc length). Pros hold higher G-load (`2.65 G`) at lower yaw rate (`1.78 rad/s`) than Amateurs (`2.03 G`, `2.16 rad/s`, `p = 8.2e-13`) with quieter upper-body rotation (`43.7°` vs. `54.2°`, `p = 2.3e-4`).
- **Drift-Bounded Dead Reckoning (`src/dead_reckoning.py`):** Rather than faking position observability without GPS, `InertialDeadReckoner` uses nominal `18°` piste slope for projection (with edge-switch tilt as a diagnostic check, cohort median `16.1°`) and removes drift with zero-phase high-pass filters (`0.14 Hz` laterally, `0.12 Hz` on board yaw). Because these cutoffs sit close to slow turn cadence without RTK-GPS tuning, trajectories and RMS slip angles (`16.8°` Pro vs. `25.9°` Amateur, `p = 4.66e-3`) serve as consistent comparative estimates rather than surveyed coordinates.

![Advanced Carving Dynamics](docs/assets/fig06_advanced_carving_dynamics.png)

![Dead Reckoning Birdseye and Slip Angle](docs/assets/fig08_dead_reckoning_birdseye_and_slip.png)

---

## Cohort Benchmarks

| Metric | Sample | World Cup Pro | Amateurs | Difference | Significance |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Turn Duration (`T_tot`)** | `N = 137` baseline turns * | **1.72 ± 0.48 s** | **2.46 ± 0.60 s** | -30.1% | `p = 7.67e-13` *** |
| **Gate Entry (`T1`: `Ek -> Gk`)** | `N = 137` baseline turns * | **0.79 ± 0.45 s** | **1.06 ± 0.48 s** | -25.5% | `p = 7.58e-4` *** |
| **Gate Exit (`T2`: `Gk -> Ek+1`)** | `N = 137` baseline turns * | **0.93 ± 0.40 s** | **1.40 ± 0.58 s** | -33.6% | `p = 1.97e-7` *** |
| **Pre-Gate Lateral Jerk (`\|da_z/dt\|`)** | `N = 134` Jerk-valid * | **7.62 ± 4.38 m/s³** | **5.43 ± 1.96 m/s³** | +40.5% | `p = 3.30e-4` *** |
| **Peak Carving G-Load (`G_peak`)** | `N = 156` turns (13 runs) | **2.65 G** | **2.03 G** | +30.5% | `p = 8.2e-13` *** |
| **Carving Slip Angle (`β_slip, RMS`)** | `N = 13` runs (6 riders) | **16.8°** | **25.9°** | -35.1% | `p = 4.66e-3` ** |

<sub>* The ANOVA timing rows preserve the 12-run baseline benchmark (143 legacy turns minus 6 fall/stop outliers >= 4.0 s -> `N = 137`: 72 Pro, 65 Amateur); the quaternion-aligned `detect_turns()` captures all 12 turns across all 13 OPAL runs (`N = 156`: 84 Pro, 72 Amateur). Turn- and run-level tests treat repeated observations per rider as independent (`N = 6` athletes total).</sub>

---

## Interactive 3D Viewer & Notebooks

- **Public Anonymized 3D Viewer ([Live in Browser](https://andreaferroni.github.io/demos/snowboard-3d.html) · [`docs/assets/mannequin_demo_3d.html`](docs/assets/mannequin_demo_3d.html)):** Standalone Three.js viewer (`< 1 MB`) with 2 anonymized runs (`World Cup Pro (Regular)` vs. `Amateur (Goofy)`), 3D functional knee + ISB posture, per-DoF toggles, an `18°` slope grid, and live telemetry. [Launch the live 3D viewer directly in your browser](https://andreaferroni.github.io/demos/snowboard-3d.html), download the raw HTML from GitHub, or build locally with data:

```bash
.venv/bin/python scripts/build_mannequin_viewer.py --public-demo   # Public 2-run anonymized demo
.venv/bin/python scripts/build_mannequin_viewer.py                 # Full 19-clip local viewer (git-ignored)
```

- **Executed Notebooks ([`notebooks/`](notebooks/)):** 7 executed notebooks with saved plots (limited to representative Pro vs. Amateur examples where raw streams appear) and `Open in Colab` / `nbviewer` links:
  - `01_visualize_atleta_01.ipynb` — Interactive Fourier-series & Butterworth low-pass lab
  - `02_spectral_analysis_and_filtering.ipynb` — Welch PSD & cutoff evaluation
  - `03_turn_segmentation_validation.ipynb` — Turn segmentation vs. 250 fps Kinovea video
  - `04_turn_segmentation_visualizer.ipynb` — Four-phase ANOVA & outlier rejection
  - `05_joint_kinematics_analysis.ipynb` — Functional knee / ISB Cardan angles & cohort ROM
  - `06_dead_reckoning_analysis.ipynb` — High-pass dead reckoning, slope check & slip angle
  - `07_orientation_ekf_benchmark.ipynb` — 6-DoF vs. 9-DoF MEKF attitude & gyro bias recovery

---

## Repository Layout

```text
.
├── docs/
│   ├── 01_spectral_analysis_and_filtering.md       # Sensor placement, Welch PSD & filtfilt
│   ├── 02_turn_segmentation_and_biomechanics.md    # Kinovea validation, ANOVA & Simpson's Paradox
│   ├── 03_joint_kinematics_and_mekf.md             # 6-state MEKF + functional/ISB kinematics
│   ├── 04_carving_dynamics_and_dead_reckoning.md   # Carving dynamics, slope check & 0.14 Hz HP track
│   └── assets/                                     # Figures (fig00..fig08), GIF & public 3D demo HTML
│       └── mannequin_demo_3d.html
├── notebooks/                                      # 7 executed notebooks (01..07) with Colab/nbviewer
├── scripts/
│   ├── analyze_dead_reckoning.py                   # Figure 08 dead-reckoning & slip benchmark
│   ├── analyze_joint_kinematics.py                 # Figure 05 knee/hip/trunk kinematics benchmark
│   ├── audit_pipeline_invariants.py                # End-to-end numerical invariant checker
│   ├── build_mannequin_viewer.py                   # Three.js 3D viewer builder (--public-demo / local)
│   ├── generate_mannequin_preview_gif.py           # Chase-cam Three.js GIF recorder (Chromium + ffmpeg)
│   ├── plot_carving_dynamics.py                    # Figure 06 carving G-load & yaw benchmark
│   └── plot_segmentation_comparison.py             # Figure 07 athlete turn segmentation comparison
├── src/
│   ├── models.py                                   # Dataclasses: Athlete, TrialData, ImuReading
│   ├── loader.py                                   # HDF5/C3D/CSV lazy ingestion & anthropometry
│   ├── filter.py                                   # Zero-phase Butterworth low-pass filtering
│   ├── segmentation.py                             # Turn segmentation & 3D PCA dual-band kinematics
│   ├── kinematics.py                               # Fault recovery, functional knee axis & ISB ZXY
│   ├── orientation_ekf.py                          # Standalone 6-state MEKF quaternion & bias filter
│   ├── dynamics.py                                 # World-frame G-load, centripetal v_CoM & yaw rate
│   └── dead_reckoning.py                           # Slope diagnostic & 0.14 Hz HP dead reckoning
├── tests/                                          # 12 synthetic + 7 OPAL data-gated tests (pytest)
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Quickstart & Testing

```bash
git clone https://github.com/AndreaFerroni/snowboard-imu-kinematics.git
cd snowboard-imu-kinematics
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Without local data/: runs all 12 synthetic tests (skips 7 OPAL data tests cleanly)
# With local data/: runs all 19 tests
pytest -v
```

### Runnable Synthetic Example (Works Without `data/`)

```python
import numpy as np
from src.models import ImuReading, TrialData
from src.segmentation import detect_turns
from src.dynamics import BodyDynamics, GRAVITY_MS2
from src.dead_reckoning import InertialDeadReckoner

fs, f_turn = 128.0, 0.30
t = np.arange(int(28.0 * fs)) / fs
wy = 2.0 * np.cos(2.0 * np.pi * f_turn * (t - 1.5))
az = -4.0 * np.sin(2.0 * np.pi * f_turn * (t - 1.5))
q_id = np.tile([1.0, 0.0, 0.0, 0.0], (len(t), 1))

trial = TrialData(
    trial_name="synthetic_slalom",
    athlete_id="demo",
    sensors={
        "shank_l": ImuReading(sensor_id="shank_l", fs=fs, time=t, quat=q_id,
                              acc=np.column_stack([np.full_like(t, -GRAVITY_MS2), 0*t, az]),
                              gyr=np.column_stack([0*t, wy, 0*t])),
        "pelvis": ImuReading(sensor_id="pelvis", fs=fs, time=t, quat=q_id,
                             acc=np.column_stack([-az, 0*t, np.full_like(t, GRAVITY_MS2)]),
                             gyr=np.column_stack([0*t, wy, 1.4*np.sin(2.0*np.pi*f_turn*(t - 1.5))])),
    },
)
turns = detect_turns(trial, stance="regular")
dyn = BodyDynamics(trial, stance="regular").process(turns=turns)
dr = InertialDeadReckoner(fs=fs).process(dyn, turns=turns)
print(f"Turns: {len(turns)} | Downhill: {dr.x_piste_m[-1]:.1f} m | RMS Slip: {dr.slip_rms_deg:.1f} deg")
```

With local OPAL data under `data/`, replace `trial` with `DataLoader("data").load_athlete("atleta_01")["discesa_1"]` and pass `JointKinematics(...).process().shank_edging_roll_deg`.

---

## License

Source code and documentation are released under the [MIT License](LICENSE). Raw experimental telemetry files (`.h5`, `.c3d`, subject metadata CSVs) and locally exported full-cohort viewers (`docs/assets/snowboard_mannequin_3d.html`) remain strictly local and untracked under athlete privacy agreements.
