# 01 — Sensor Placement, Spectral Analysis & Zero-Phase Filtering

**[← Back to Main README](../README.md)** | **[Next: Turn Segmentation & Biomechanical Analysis →](02_turn_segmentation_and_biomechanics.md)**

---

## 1. Choosing the Reference Sensor & Axis

Before designing any filter or turn detector, we need to identify which wearable sensor and local axis track edge-to-edge board reversals most reliably across all riders.

![Sensor Placement and Leading Shank Selection](assets/fig00_sensor_placement_and_shank_selection.png)

### Local Sensor Axes (`statica` & `fe_sx` Checks)
Each APDM Opal (128 Hz) pod is strapped to the leg with the orientation shown in **Panel A**:
- **X-axis (Red, Distal/Longitudinal):** Runs down the shin and thigh toward the boot (`acc_x ≈ -9.5 m/s²` during quiet standing). Angular velocity `ω_x` captures axial rotation around the limb.
- **Y-axis (Green, Anterior):** Points straight forward from the front of the shin. With alpine bindings angled forward at 45°–55°, tilting the board onto its heel or toe edge rotates the lower leg largely around this axis (`ω_y`).
- **Z-axis (Blue, Mediolateral):** Perpendicular to the leg's sagittal plane. Angular velocity `ω_z` measures knee and ankle flexion-extension (verified during isolated squat trials `fe_sx`/`fe_dx`), while acceleration `a_z` records lateral centripetal reaction force during carved turns.

### Why `ω_y` Works Better Than `ω_x` and `ω_z` (Panel B)
Looking closely at **Panel A**, the frontal diagram shows the athlete standing with feet at `0°` facing forward, so the board's nose-to-tail axis appears aligned with **`Z` (Blue)**. Two physical facts explain why **Panel B** uses **`ω_y` (Green)** and why Stage 2 extracts full 3D roll:

1. **Forward Binding Angle Splits Board Roll Across `Y` and `Z`:** If a rider used bindings at `θ_bind = 0°` perpendicular to the board, rolling onto an edge would occur purely around the mediolateral axis `Z`. In Parallel Giant Slalom with hard-shell alpine boots, front bindings are rotated forward by `θ_bind ≈ 45°–55°` toward the nose, projecting board roll onto both horizontal shin axes:

$$\omega_{\text{board roll}} \approx \sin(\theta_{\text{bind}})\,\omega_y + \cos(\theta_{\text{bind}})\,\omega_z$$

   In 1.0 Hz filtered descent data (`discesa_1`), `Y` and `Z` carry comparable energy (`atleta_01`: `RMS(ω_y) = 1.09 rad/s`, `RMS(ω_z) = 0.98 rad/s`; Goofy rider `atleta_02`: `0.74` vs. `1.04 rad/s`).
2. **Knee Flexion Disturbs `ω_z`, While `ω_y` Remains Clean:** Although `ω_z` captures the `cos(θ_bind)` part of board roll, **`Z`** is also the flexion-extension hinge of the knee and ankle. In isolated knee flexion trials (`fe_sx`/`fe_dx`), `RMS(ω_z)` reaches `2.9–3.1 rad/s` compared to `~0.4 rad/s` on `ω_y` (`atleta_01`/`03`). Because riders bend and extend their knees in *both* Backside and Frontside turns, `ω_z` mixes knee flexion with board roll and loses alternating symmetry (**Panel B**, orange curve). Because **`ω_y`** is orthogonal to the knee hinge, it isolates the alternating `sin(θ_bind)` edge reversals that match 250 fps Kinovea frames (**Panel B**, blue curve).

- **`ω_y` (Anterior Roll):** Clean alternating positive and negative peaks aligned with the 13 optical edge switches (`E1..E13`), positive on Backside entry (`ω_y > 0` for Regular) and negative on Frontside (`ω_y < 0`).
- **`ω_z` (Mediolateral / Knee Flexion + Roll Mix):** Combines knee flexion-extension with part of board roll, obscuring turn-to-turn symmetry.
- **`ω_x` (Axial Twist):** Smaller amplitude during clean carves and sensitive to rear-foot skidding in amateurs.
- **Stage 2 Roll Calibration & PCA:** Because different binding angles shift how much board roll falls on `ω_y` versus `ω_z`, Stage 2 ([`src/segmentation.py`](../src/segmentation.py)) recovers stance-invariant board roll from 3D quaternions for turn detection and uses 3D PCA over `(ω_x, ω_y, ω_z)` in dual-band kinematics regardless of mounting orientation.

### Why Use the Leading Shank (`shank_l` / `shank_r`) (Panel C)
Moving higher up the body produces smoother curves, yet three practical reasons require using the leading shank:
1. **Boot Coupling vs. Joint Damping:** Hard-shell alpine boots clamp the lower leg tightly to the front binding. Further up the chain (`thigh`, `pelvis`, `trunk`, **Panel C**), knee and hip flexion absorb motion, reducing roll amplitude by over 50% and adding phase lag as the rider stabilizes the upper body.
2. **Turn Initiation Mechanics:** The front knee and shin initiate the turn (`E_k`) by tilting the front of the board onto the snow, whereas the rear leg often skids in less experienced riders.
3. **Full OPAL Cohort Coverage:** Half the OPAL cohort (`atleta_01`, `03`, `04`) wore 7 IMUs across both legs, while `atleta_02`, `05`, and `06` wore the 4-IMU configuration (`trunk`, `pelvis`, leading `thigh`, leading `shank`) with no rear-leg or board sensor. The leading shank is the only distal leg sensor available across all 6 OPAL athletes (all 13 descent runs).

---

## 2. Frequency Separation via Welch PSD

On glacier ice, raw shin telemetry combines two clear frequency bands:
- **Carving Turn Cycle (0.3–1.0 Hz):** Giant slalom turns last roughly 1.4–2.8 s, placing the full Backside + Frontside cycle around `0.25–0.40 Hz` with its second harmonic below `1.0 Hz`.
- **Ice Chatter & Gate Impacts (5–45 Hz):** Stick-slip vibration along the steel edge on packed snow, strap oscillation, and gate impacts fill higher frequencies above `5 Hz`.

![Welch PSD and Cutoff Selection](assets/fig01_welch_psd_and_cutoff.png)

Welch PSD (`scipy.signal.welch`, Hann window, `N_fft = 512`) on `discesa_1` shows a sharp roll-rate peak between `0.35` and `0.55 Hz`, with **68–75%** of total `ω_y` energy sitting below `1.0 Hz`. Lateral acceleration `a_z` contains far stronger high-frequency vibration above `5 Hz`, hiding the underlying centripetal curve unless low-pass filtered.

---

## 3. Selecting the 1.0 Hz Cutoff

To strip ice vibration without smoothing away fast professional transitions or leaving double-peaked plateaus in amateur skids, we compared five cutoffs (`5.0, 3.0, 2.0, 1.0, 0.8 Hz`) against 250 fps Kinovea ground-truth timestamps:

| Cutoff `f_c` | Behavior on Leading Shank (`ω_y` and `a_z`) | Suitability for Segmentation |
| :---: | :--- | :--- |
| **5.0 Hz** | Retains mid-band board rebound and terrain bumps, creating multiple local extrema per turn. | Poor — requires aggressive peak filtering. |
| **2.0 Hz** | Removes fast chatter, but preserves double-peaked plateaus during long amateur skids. | Moderate — occasional extra peaks in amateurs. |
| **1.0 Hz** | Isolates the turn cycle cleanly, matching the 13-edge protocol sequence (`expected_edges=13`) cleanly. | **Optimal** — clean alternation across all 12 baseline runs. |
| **0.8 Hz** | Rounds rapid transitions in World Cup riders (`T_tot ≈ 1.5 s`), underestimating peak `\|ω_y\|`. | Poor — flattens fast pro peaks. |

---

## 4. Zero-Phase Butterworth Implementation

A causal IIR low-pass filter at `1.0 Hz` shifts peaks forward by 150–300 ms, breaking direct millisecond alignment against 250 fps video frames. [`src/filter.py`](../src/filter.py) therefore applies a **4th-order zero-phase Butterworth filter** (`scipy.signal.filtfilt`, forward and backward pass), giving an effective 8th-order roll-off (-48 dB/octave, `-6 dB` at `f_c = 1.0 Hz` from two `-3 dB` passes) with zero phase lag:

$$H_{\text{eff}}(j\omega) = |H_4(j\omega)|^2 = \frac{1}{1 + (\omega / \omega_c)^{8}}, \qquad \angle H_{\text{eff}}(j\omega) = 0$$

```python
from src.filter import butterworth_lowpass

# Zero-phase 4th-order Butterworth low-pass at 1.0 Hz
wy_filtered = butterworth_lowpass(shank.gyr[:, 1], cutoff_hz=1.0, fs=shank.fs, order=4)
az_filtered = butterworth_lowpass(shank.acc[:, 2], cutoff_hz=1.0, fs=shank.fs, order=4)
```
