# Snowboard World Cup Telemetry & Constrained Dead Reckoning

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-pytest%20passing-success.svg)](tests/)
[![Domain](https://img.shields.io/badge/Domain-Inertial%20Biomechanics-orange.svg)]()

A modular Python framework for processing wearable Inertial Measurement Unit (IMU) telemetry, extracting 4-phase giant slalom turn timing, and benchmarking **World Cup professional snowboarders** against **skilled amateurs** from on-snow acquisitions at the Val Senales glacier.

> **Note on Raw Telemetry Data**: Raw experimental recordings (`data/raw/*.h5`, `*.c3d`, high-speed videos, and subject metadata `.csv` files) are excluded from version control due to multi-gigabyte binary size and athlete data privacy agreements. All pre-rendered analysis notebooks, figures (`docs/assets/`), and synthetic unit tests (`pytest`) run out of the box without requiring the local raw dataset.

---

## Technical Documentation & Engineering Notes

To keep this overview concise, detailed signal processing derivations, validation benchmarks, and statistical analyses are organized into dedicated technical documents:

1. **[Spectral Analysis & Zero-Phase Filtering (`docs/01_spectral_analysis_and_filtering.md`)](docs/01_spectral_analysis_and_filtering.md)**  
   Static gravity calibration, Welch Power Spectral Density (PSD) characterization, cumulative energy analysis, and cutoff sensitivity ($f_c = 1.0\text{ Hz}$ via 4th-order zero-phase Butterworth `filtfilt`).
2. **[Turn Segmentation & Biomechanical Performance (`docs/02_turn_segmentation_and_biomechanics.md`)](docs/02_turn_segmentation_and_biomechanics.md)**  
   Coupled edge-switch ($E_k$) and gate-crossing ($P_k$) detection on the leading shank, $250\text{ fps}$ Kinovea video validation, fall/stop outlier rejection, one-way ANOVA benchmarks, elastic recoil dynamics (Lateral Jerk & Whip Effect), and Regular vs. Goofy stance stratification.

Interactive exploration notebooks are available in [`notebooks/`](notebooks/):
- [`notebooks/02_spectral_analysis_and_filtering.ipynb`](notebooks/02_spectral_analysis_and_filtering.ipynb) — Frequency-domain analysis and filter design across the OPAL cohort.
- [`notebooks/04_turn_segmentation_visualizer.ipynb`](notebooks/04_turn_segmentation_visualizer.ipynb) — Two-column Backside/Frontside turn inspector, video alignment, and statistical ANOVA.

---

## Pipeline Summary & Key Visual Results

### 1. Sensor Placement & Why Leading-Shank Roll Rate ($\omega_y$)
On the tibia, the IMU local axes are aligned with **X** (distal along the shaft), **Y** (anterior out of the shin), and **Z** (mediolateral). Because hard-shell alpine boots lock the ankle joint and bindings are canted forward ($45^\circ\text{–}55^\circ$), tilting the leading shank (`shank_l` for Regular, `shank_r` for Goofy) around its anterior **Y-axis ($\omega_y$)** directly captures snowboard edge-to-edge inversion, whereas sagittal flexion-extension ($\omega_z$) does not reverse polarity between Backside and Frontside turns, and proximal segments (`thigh`, `pelvis`, `trunk`) are mechanically damped by knee and hip articulation. Moreover, the leading shank is present across both the 7-IMU full bilateral setup and the streamlined 4-IMU front-leg setup (`atleta_02`, `05`, `06`).

![Sensor Placement and Leading Shank Selection](docs/assets/fig00_sensor_placement_and_shank_selection.png)

### 2. Frequency Domain & Cutoff Selection ($f_c = 1.0\text{ Hz}$)
Raw tibial sensors on hard glacier snow capture broadband stick-slip chattering ($8\text{ – }45\text{ Hz}$) superimposed on the macroscopic turn cycle ($0.3\text{ – }1.0\text{ Hz}$). Welch PSD analysis confirms that over $70\%$ of the leading shank roll rate ($\omega_y$) spectral energy lies below $1.0\text{ Hz}$. Applying a 4th-order zero-phase Butterworth filter at $f_c = 1.0\text{ Hz}$ isolates the 13 alternating edge transitions without phase lag.

![Spectral Analysis and Filter Cutoff](docs/assets/fig01_welch_psd_and_cutoff.png)

*Full derivation, sensor orientation analysis, and cutoff comparison ($5.0, 3.0, 2.0, 1.0, 0.8\text{ Hz}$): [docs/01_spectral_analysis_and_filtering.md](docs/01_spectral_analysis_and_filtering.md).*

---

### 3. Coupled Edge-Switch ($E_k$) & Gate Passage ($P_k$) Segmentation
Each giant slalom run consists of 12 turns bounded by **13 edge switches** ($E_1 \dots E_{13}$, alternating extrema of $\omega_y$ on the leading shank) and **12 coupled gate passages** ($P_1 \dots P_{12}$, bounded extrema of mediolateral acceleration $a_z$ within $[E_k, E_{k+1}]$). Benchmarked against $250\text{ fps}$ high-speed video (Kinovea), edge-switch detection achieves a Mean Absolute Error of **$96.4\text{ ms}$**.

![Turn Segmentation Overview](docs/assets/fig02_turn_segmentation_overview.png)

---

### 4. World Cup Pro vs. Amateur Biomechanical Benchmark ($N = 137$ Turns)
After removing 6 anomalous turns ($T_{\text{tot}} \ge 4.0\text{ s}$) caused by mid-course falls and post-finish braking stops, one-way ANOVA reveals how elite riders generate speed and elastic rebound:

![Pro vs Amateur ANOVA Boxplots](docs/assets/fig04_pro_vs_amateur_anova.png)

| Biomechanical Metric | World Cup Pro ($N=72$) | Amateurs ($N=65$) | Difference ($\Delta$) | One-Way ANOVA ($p$-value) |
| :--- | :---: | :---: | :---: | :--- |
| **Total Turn Duration ($T_{\text{tot}}$)** | **$1.72 \pm 0.48\text{ s}$** | **$2.46 \pm 0.60\text{ s}$** | $-30.1\%$ | $p = 7.67 \times 10^{-13}$ *** |
| **Gate Entry Phase ($T_1: E_k \to P_k$)** | **$0.79 \pm 0.45\text{ s}$** | **$1.06 \pm 0.48\text{ s}$** | $-25.5\%$ | $p = 7.58 \times 10^{-4}$ *** |
| **Gate Exit Phase ($T_2: P_k \to E_{k+1}$)** | **$0.93 \pm 0.40\text{ s}$** | **$1.40 \pm 0.58\text{ s}$** | $-33.6\%$ | $p = 1.97 \times 10^{-7}$ *** |
| **Peak Roll Rate ($|\omega_y|$)** | **$1.91 \pm 0.57\text{ rad/s}$** | **$1.58 \pm 0.40\text{ rad/s}$** | $+20.9\%$ | $p = 1.13 \times 10^{-4}$ *** |
| **Pre-Gate Lateral Jerk ($|da_z/dt|$ in $T_1$)** | **$7.62 \pm 4.38\text{ m/s}^3$** | **$5.43 \pm 1.96\text{ m/s}^3$** | $+40.5\%$ | $p = 3.30 \times 10^{-4}$ *** |
| **Post-Gate Roll Accel. ($|\alpha_y|$ in $T_2$)** | **$4.31 \pm 1.54\text{ rad/s}^2$** | **$3.48 \pm 1.50\text{ rad/s}^2$** | $+23.9\%$ | $p = 1.97 \times 10^{-3}$ ** |

- **Early Edge Loading & Elastic Recoil**: Professionals exhibit a **+40.5% higher lateral jerk in $T_1$** ($p = 0.00033$), bending the snowboard above the fall line to store elastic strain energy before the gate. Immediately after $P_k$, rapid unloading releases the board's camber (*whip effect*), driving roll acceleration to $4.31\text{ rad/s}^2$ in $T_2$ and cutting exit duration by half a second compared to amateurs who skid sideways below the gate.
- **Stance Independence (Simpson's Paradox)**: Within the World Cup group, Regular ($1.74 \pm 0.23\text{ s}$) and Goofy ($1.67 \pm 0.77\text{ s}$) riders show identical turn timing ($p = 0.583$). Apparent pooled differences are entirely explained by group composition (73% Pro in Regular vs. 66% Amateur in Goofy).

*Detailed tables and biomechanical discussion: [docs/02_turn_segmentation_and_biomechanics.md](docs/02_turn_segmentation_and_biomechanics.md).*

---

## Sensor Systems & Experimental Cohort

| System | Native $f_s$ | Target $f_s$ | Format | IMUs / Subject | Cohort |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **APDM Opal** | 128 Hz | 128 Hz | HDF5 (`.h5`) | 4 or 7 IMUs | `atleta_01` – `atleta_06` (3 Pro, 3 Amateur) |
| **Cometa Wave Track** | 2000 Hz | 285 Hz | C3D (`.c3d`) | 8 IMUs | `atleta_07` – `atleta_12` (4 Pro, 2 Amateur) |

---

## Repository Architecture

```text
.
├── docs/
│   ├── 01_spectral_analysis_and_filtering.md      # PSD & zero-phase filter design notes
│   ├── 02_turn_segmentation_and_biomechanics.md   # Segmentation, Kinovea validation & ANOVA
│   └── assets/                                    # Generated figures for documentation
├── notebooks/
│   ├── 02_spectral_analysis_and_filtering.ipynb   # Spectral & cutoff exploration notebook
│   └── 04_turn_segmentation_visualizer.ipynb      # Turn inspector & statistical analysis
├── scripts/
│   ├── debug_athlete.py                           # CLI inspection utility for athlete trials
│   └── test_filter.py                             # CLI verification for filter & segmentation
├── src/
│   ├── models.py                                  # Dataclasses: Athlete, TrialData, ImuReading
│   ├── loader.py                                  # HDF5/CSV lazy ingestion and slicing
│   ├── filter.py                                  # Zero-phase Butterworth low-pass filtering
│   └── segmentation.py                            # 13-edge / 12-gate turn segmentation engine
├── tests/
│   └── test_segmentation.py                       # Automated pytest suite across OPAL cohort
├── pytest.ini                                     # Test runner configuration
├── requirements.txt                               # Python dependencies
└── README.md
```

---

## Quickstart

### 1. Environment Setup

```bash
git clone <repo-url>
cd "Progetto 1 — Snowboard World Cup Telemetry & Dead Reckoning"
pip install -r requirements.txt
pytest
```

### 2. Loading Telemetry & Running Turn Segmentation

```python
from src.loader import DataLoader
from src.segmentation import detect_turns_and_gates

loader = DataLoader(data_root="data")
athlete = loader.load_athlete("atleta_01")
trial = athlete["discesa_1"]

# Extract 13 alternating edge switches, 12 gate crossings, and T1/T2 phase timings
turns, edge_indices, gate_indices = detect_turns_and_gates(trial, stance=athlete.stance)

for t in turns[:4]:
    print(
        f"Turn {t.turn_index:02d} ({t.turn_type:9s}) | "
        f"T1: {t.t1_entry:.2f}s | T2: {t.t2_exit:.2f}s | "
        f"Duration: {t.duration:.2f}s | Peak |wy|: {abs(t.peak_roll_rate):.2f} rad/s"
    )
```

---

## License

Research and portfolio project. Raw experimental telemetry files (`.h5`, `.c3d`, and subject metadata CSVs) remain strictly local and untracked in accordance with athlete privacy agreements.
