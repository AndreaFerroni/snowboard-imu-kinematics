# 03 — Orientation MEKF & 3D Functional Joint Kinematics

**[← Previous: Turn Segmentation & Biomechanics](02_turn_segmentation_and_biomechanics.md)** | **[Back to Main README](../README.md)** | **[Next: Carving Dynamics & Dead Reckoning →](04_carving_dynamics_and_dead_reckoning.md)**

---

## 1. Orientation Sources: Runtime Pipeline vs. Filter Benchmark

On outdoor snow runs, factory IMU firmware produces reliable quaternions on healthy sensors, yet can diverge completely if one gyroscope develops a large bias. Rather than replacing every factory stream or ignoring faulty pods, the codebase separates runtime fault recovery from a custom orientation filter benchmark:

1. **Runtime Joint Kinematics ([`src/kinematics.py`](../src/kinematics.py), `JointKinematics`):** Uses factory 9-DoF APDM Opal quaternions (`sens.quat`) on every pod that passes our `statica` health screen, and switches faulty units to bias-compensated `acc + gyr` reconstruction (`reconstruct_quat_from_acc_gyr`). Relative orientations then drive a closed-form PCA knee hinge and ISB Cardan `ZXY`/`ZYX` decompositions for hip and trunk.
2. **Standalone Attitude Filter ([`src/orientation_ekf.py`](../src/orientation_ekf.py), `OrientationEKF`):** Implements a self-contained **6-state Error-State Multiplicative EKF on `SO(3)`** from raw `acc`, `gyr`, and optional `mag` to benchmark dynamic high-G gravity gating, magnetometer yaw stabilization, and online gyro-bias recovery against Opal reference quaternions ([`notebooks/07_orientation_ekf_benchmark.ipynb`](../notebooks/07_orientation_ekf_benchmark.ipynb)). Note that `OrientationEKF` is tested independently and is not called inside runtime `JointKinematics`.

---

## 2. 6-State Error-State (Multiplicative) EKF on `SO(3)`

Filtering 4-element quaternions linearly breaks unit norm (`||q|| = 1`), while filtering global Euler angles hits gimbal lock near `±90°` pitch. `OrientationEKF` tracks small orientation errors in the 3D tangent space around the nominal unit quaternion:

- **Nominal State:** `(q_wxyz, b_g)`, stepped forward via exponential-map integration `q_k = q_{k-1} ⊗ Exp((ω_k - b_g) * dt)`.
- **Error State:** `δx = [δθᵀ, δb_gᵀ]ᵀ` in `R^6`, propagated through the linearized state matrix:

$$F = \begin{bmatrix} I_3 - [\boldsymbol{\omega}\times]\Delta t & -I_3 \Delta t \\ 0 & I_3 \end{bmatrix}$$

- **Dynamic Gravity Gating:** Accelerometer tilt updates (`h_acc = R_wbᵀ e_z`) run only when `| ||a_k|| - g | <= 2.5 m/s²` (so tilt correction shuts off above `~1.25 G`, covering the `57.9%` of carved turns with high centrifugal acceleration), with noise inflated linearly (`σ_a = σ_base + gain * | ||a_k|| - g |`) inside the gate. This prevents 2–2.6 G turns from pulling vertical tilt toward centrifugal load, while gyro bias updates pause during gated intervals.
- **Joseph Update & Reference Comparison:** Covariance updates use the symmetric Joseph form `P <- (I - KH) P (I - KH)ᵀ + K R Kᵀ`. Evaluated against factory APDM Opal quaternions (themselves a filtered commercial reference, not optical ground truth), adding horizontal magnetometer stabilization reduces median pelvis geodesic difference from `77.6°` (expected 6-DoF yaw drift without a magnetometer) to `9.9°` (9-DoF). For future magnetometer-free setups under continuous acceleration, filtering specific force in an almost-inertial frame (VQF; Laidig & Seel, *Information Fusion* 2023) is a natural extension beyond fixed-threshold gating.

---

## 3. Functional Joint Calibration & Fault Recovery

Even clean segment orientations present two practical issues on snow: straps rotated slightly around the thigh or shank leak knee flexion into fake abduction or rotation (*crosstalk*), and MEMS hardware faults can corrupt one pod mid-session.

### Automatic Health Check & Fallback
Before computing any joint angle, `_get_healthy_quat()` audits each sensor's upright `statica` trial:
- Pods with stationary gyro bias `||mean(ω_stat)|| > 0.15 rad/s` or static quaternion-vs-gravity tilt error above `15°` (such as `atleta_04`'s degraded `thigh_r` pod at `+1.81 rad/s`) are flagged automatically.
- `reconstruct_quat_from_acc_gyr()` subtracts the static gyro bias, integrates a nonlinear complementary filter (`α = 0.985`, correcting tilt only inside `7.5 < ||a_k|| < 12.5 m/s²`), and calls `_align_reconstructed_yaw_to_partner()` to match its initial anterior heading (`+X_A`) at `t = 0` to the healthy partner segment.

### ISB Alignment & Functional Knee Axis (PCA of `ω_rel`)

```mermaid
flowchart LR
    RAW["Synchronized 128 Hz IMUs<br/>(Shank, Thigh, Pelvis, Trunk)"] --> QA["Static Health Audit<br/>(Gyro Bias & Gravity Check)"]
    QA -->|"Healthy / Repaired Quats"| ANAT["ISB Anatomical Alignment<br/>(+X Ant, +Y Sup, +Z Left) + Statica Boresight"]
    ANAT --> KNEE["Leading Knee: Functional Hinge<br/>Dominant PCA Axis of Relative ω<br/>+ Swing-Twist Decomposition"]
    ANAT --> UPPER["Hip, Trunk & Trunk-Board<br/>Cardan ZXY / ZYX Decompositions"]
    ANAT --> SHANK["Leading Shank Gravity Angles<br/>(Edging Roll, Tilt, Sagittal Pitch)"]
```

- **Leading Knee (`estimate_hinge_axis` + `decompose_hinge_swing_twist`):** Rather than relying purely on strap placement, `estimate_hinge_axis` computes relative angular velocity `ω_rel` from `q_rel`, keeps the fastest 50% of samples, and finds the dominant eigenvector of `Σ ω_rel ω_relᵀ` in closed form (sign oriented toward `+Z_A`), inspired by functional-axis principles (Seel et al., 2014). `decompose_hinge_swing_twist` then isolates pure flexion about that axis from residual swing. One limitation remains: `q_rel = q_prox⁻¹ ⊗ q_dist` still assumes shared yaw between thigh and shank, explaining why `atleta_04`'s unmagnetized fallback drifts into negative excursions (`-28.6°` / `-11.1°`) while healthy 9-DoF pairs remain positive.
- **Hip, Pelvis & Trunk (`hip`, `trunk`, `trunk_board`):** Track 3-DoF posture and upper-body counter-rotation via `statica`-boresighted ISB Cardan `ZXY` (and `ZYX` for `trunk_board` relative to the front binding).

---

## 4. Cohort Verification & 3D Inspection

![Knee Kinematics and Edging Roll](assets/fig05_knee_kinematics_and_edging.png)

Adding a nominal `+22°` flexed snowboard stance offset (representative static posture offset relative to full extension, not individually surveyed) to `knee_angles_deg[:, 0]` yields consistent trajectories across healthy World Cup Pros (`atleta_01`: run medians `47.3°`, `47.2°`, `44.4°`, peaks up to `109.7°`; `atleta_02`: `37.4°` / `24.0°`; `atleta_03`: `41.3°` / `36.6°`) and Amateurs (`atleta_05`: `39.2°` / `40.9°`; `atleta_06`: `59.7°` / `63.3°`, peak `124.8°`; recovered `atleta_04`: `32.0°` / `37.5°`).

![3D Kinematic Mannequin Viewer Preview](assets/mannequin_3d_preview.gif)

Open [`mannequin_demo_3d.html`](assets/mannequin_demo_3d.html) locally in any browser (or build the full 6-athlete local viewer via `.venv/bin/python scripts/build_mannequin_viewer.py`) to inspect synchronized 3D posture alongside edging roll, shank pitch, knee flexion, and turn markers (`E_k`, `G_k`).

---

## 5. Rejected Alternatives: Open-Chain DH-UKF and 2D Accelerometer Fusion

Two standard alternatives from the literature were tested directly on these runs and rejected:

1. **Open-Chain Denavit-Hartenberg UKF (Tested & Retired):** Open serial DH chains (such as El-Gohary & McNames 2012/2015 for upper-limb reaching) assume a stationary base and zero-velocity pauses (ZUPT) where gravity-transport equations observe joint angles. On a snowboard, *both* boots sit locked to one flexing deck under continuous 2+ G loads with zero static pauses, leaving a single-leg open chain ill-posed. Once segment attitude is resolved on `SO(3)`, filtering relative angles through a serial chain added no physical observability and damped dynamic knee troughs.
2. **Classic Seel (2014) 2D Accelerometer-Angle Fusion (Tested & Rejected):** The original magnetometer-free Seel (2014) formulation optimizes local joint axes and joint centers to combine gyro integration with `atan2` of transported joint accelerations in the hinge plane. While effective during slow walking where gravity dominates, centripetal acceleration in carving swaps sides across edge switches and crosses zero, causing `atan2` to jump by multiples of 360° even on low-pass filtered data. Resolving 3D orientations on `SO(3)` first and extracting a PCA functional axis via swing-twist avoids both failure modes (consistent with alpine skiing methods like Fasel et al., *IEEE JBHI* 2018).
