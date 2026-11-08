# Sensor Placement, Spectral Analysis & Zero-Phase Filtering

**[← Back to Main README](../README.md)** | **[Next: Turn Segmentation & Biomechanical Analysis →](02_turn_segmentation_and_biomechanics.md)**

---

## 1. Anatomical Sensor Placement & Why Leading-Shank $\omega_y$

Before designing the filtering and segmentation pipeline, we must select the anatomical segment and local sensor axis that most directly reflect the physical edge-to-edge inversion of the snowboard across all subjects.

![Sensor Placement and Leading Shank Selection](assets/fig00_sensor_placement_and_shank_selection.png)

### A. Local Coordinate Frame Orientation (Verified via `statica` & `fe_sx` Trials)
Each APDM Opal ($128\text{ Hz}$) and Cometa ($2000/285\text{ Hz}$) unit is strapped to the lower limb with the following local coordinate convention (**Panel A**):
- **X-axis (`Red`, Distal/Longitudinal)**: Aligned vertically along the tibial and femoral shaft (pointing downward toward the boot). During the quiet standing trial (`statica`), `acc_x` measures approximately $-9.5\text{ m/s}^2$. Rotation around this axis ($\omega_x$) corresponds to internal/external axial rotation (yaw steering).
- **Y-axis (`Green`, Anterior/Roll)**: Pointing forward out of the anterior crest of the tibia. Because alpine giant slalom bindings are mounted at forward canting angles of $45^\circ\text{–}55^\circ$, tilting the tibia laterally around its anterior axis ($\omega_y$) projects directly onto the **roll / edge-to-edge inversion** of the snowboard (Toeside $\leftrightarrow$ Heelside).
- **Z-axis (`Blue`, Mediolateral)**: Perpendicular to the sagittal plane of the leg. Rotation around $Z$ ($\omega_z$) measures **sagittal knee flexion-extension** (verified during isolated squat calibration trials `fe_sx`/`fe_dx`), while linear acceleration $a_z$ captures the **mediolateral centripetal and normal reaction forces** during carving.

### B. Why $\omega_y$ over $\omega_x$ and $\omega_z$? (**Panel B**)
Overlaying the three filtered angular velocity components of the leading shank against $250\text{ fps}$ Kinovea video edge-switch markers (`atleta_03`, **Panel B**) shows:
- **$\omega_y$ (Anterior Roll)**: Exhibits the highest signal-to-noise ratio and **strictly alternating positive and negative peaks** phase-locked with the optical edge switches ($E_1 \dots E_{13}$). Turning onto the Backside edge produces a positive roll rate ($\omega_y > 0$ for Regular), whereas transitioning to Frontside produces a negative roll rate ($\omega_y < 0$).
- **$\omega_z$ (Sagittal Flexion/Extension)**: Because a snowboarder flexes and extends the knees during *every* turn (both Backside and Frontside), flexion-extension does not reverse polarity between alternating edges and peaks mid-turn rather than at the edge switch.
- **$\omega_x$ (Longitudinal Yaw)**: Exhibits lower amplitude in carved turns and is sensitive to rear-foot skidding in amateurs.

### C. Why the Leading Shank (`shank_l` / `shank_r`) over Other Segments? (**Panel C**)
Three hardware and biomechanical factors make the **leading shank** (`shank_l` for Regular, `shank_r` for Goofy) the mandatory reference segment:
1. **Rigid Boot-Board Coupling vs. Proximal Joint Damping**: Hard-shell alpine boots lock the ankle joint, making the distal tibia behave as a rigid mechanical extension of the front binding. Moving proximally up the kinematic chain (`thigh_l` $\to$ `pelvis` $\to$ `trunk`, **Panel C**), the knee and hip joints act as **biomechanical shock absorbers** that attenuate roll amplitude by $>50\%$ and introduce phase lag as the athlete stabilizes the upper body upright.
2. **Steering Mechanics**: In alpine carving, turn initiation ($E_k$) is led by the front knee and tibia driving the front quarter of the snowboard sidecut into the snow, whereas the rear leg is subject to tail drift in less experienced riders.
3. **100% Cohort Coverage (`4_imu_front_leg` vs. `7_imu_full`)**: While half of the OPAL cohort (`atleta_01`, `03`, `04`) wore the full bilateral setup, subjects `atleta_02`, `05`, and `06` were recorded using the streamlined 4-IMU configuration (`trunk`, `pelvis`, leading `thigh`, leading `shank`) without a rear-leg or board-mounted sensor. The leading shank is therefore the most distal lower-limb sensor available across **all 12 athletes**.

---

## 2. Frequency Domain Characterization (Welch PSD)

In alpine giant slalom snowboarding, the raw inertial signal acquired on the lower limb is a superposition of two distinct physical regimes:
1. **Macroscopic Turn Kinematics ($0.3\text{ – }1.0\text{ Hz}$)**: A giant slalom turn takes between $1.4\text{ s}$ and $2.8\text{ s}$ depending on athlete skill, corresponding to a fundamental full-cycle frequency (Backside + Frontside pair) of $f_0 \approx 0.25\text{ – }0.40\text{ Hz}$, with its second harmonic located below $1.0\text{ Hz}$.
2. **Snow-Board Interaction & Chattering ($5\text{ – }45\text{ Hz}$)**: Hard-packed glacier snow generates intense stick-slip vibrations along the steel edge, coupled with structural board resonance and soft-tissue artifact on the tibial strap.

![Welch PSD and Cutoff Selection](assets/fig01_welch_psd_and_cutoff.png)

### Key Empirical Observations
- **Power Spectral Density (Panel A)**: Applying Welch's method (`scipy.signal.welch`, Hann window, $N_{\text{fft}} = 512$) to the leading shank angular velocity ($\omega_y$) shows a sharp spectral peak centered at $0.35\text{ – }0.55\text{ Hz}$, decaying rapidly above $1.0\text{ Hz}$.
- **Cumulative Spectral Energy (Panel B)**: Over **68–75%** of the total rotational energy of $\omega_y$ is concentrated below $1.0\text{ Hz}$. Conversely, raw mediolateral acceleration ($a_z$) exhibits broadband vibrational power above $5\text{ Hz}$ caused by edge chattering on ice, which masks the underlying centripetal loading curve if left unfiltered.

---

## 3. Cutoff Frequency Selection ($f_c = 1.0\text{ Hz}$)

To select an optimal low-pass cutoff frequency without introducing false inflection points, we benchmarked five candidate cutoffs ($5.0, 3.0, 2.0, 1.0, 0.8\text{ Hz}$) against high-speed video markers (`video_edges` and `video_gates`, sampled at $250\text{ fps}$ via Kinovea):

| Cutoff $f_c$ | Behavior on Leading Shank ($\omega_y$ and $a_z$) | Suitability for Segmentation |
| :---: | :--- | :--- |
| **$5.0\text{ Hz}$** | Retains mid-frequency board rebound and terrain bumps; produces multiple local extrema per turn. | Poor — requires aggressive heuristic peak pruning. |
| **$2.0\text{ Hz}$** | Smooths high-frequency chatter, but preserves double-peaked plateaus during long amateur skids. | Moderate — occasional false edge switches in amateurs. |
| **$1.0\text{ Hz}$** | Isolates the fundamental turn harmonic cleanly; produces a strict 1-to-1 mapping with the 13 edge switches. | **Optimal** — zero false positives across all 12 runs. |
| **$0.8\text{ Hz}$** | Over-attenuates rapid edge reversals in World Cup riders ($T_{\text{tot}} \approx 1.5\text{ s}$), flattening peak amplitude. | Poor — underestimates peak roll velocity $|\omega_y|$. |

---

## 4. Zero-Phase Butterworth Implementation

Standard causal IIR filters introduce a frequency-dependent phase delay, shifting detected kinematic peaks forward in time by $150\text{ – }300\text{ ms}$ at $f_c = 1.0\text{ Hz}$. Because our validation compares IMU events directly against synchronized $250\text{ fps}$ video frames, phase distortion is unacceptable.

In [`src/filter.py`](../src/filter.py), filtering is implemented via a **4th-order zero-phase Butterworth filter** using forward-backward digital filtering (`scipy.signal.filtfilt`), yielding an effective 8th-order magnitude roll-off ($-48\text{ dB/octave}$) with **strictly zero phase lag**:

$$H_{\text{eff}}(j\omega) = |H_4(j\omega)|^2 = \frac{1}{1 + (\omega / \omega_c)^{8}}, \qquad \angle H_{\text{eff}}(j\omega) = 0$$

```python
from src.filter import butterworth_lowpass

# Zero-phase 4th-order Butterworth low-pass at 1.0 Hz
wy_filtered = butterworth_lowpass(shank.gyr[:, 1], cutoff_hz=1.0, fs=shank.fs, order=4)
az_filtered = butterworth_lowpass(shank.acc[:, 2], cutoff_hz=1.0, fs=shank.fs, order=4)
```
