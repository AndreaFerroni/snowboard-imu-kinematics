# Turn Segmentation & Biomechanical Performance Analysis

**[← Previous: Spectral Analysis & Filtering](01_spectral_analysis_and_filtering.md)** | **[Back to Main README](../README.md)**

---

## 1. Coupled Edge-Switch and Gate Segmentation Model

A giant slalom course consists of 12 consecutive turns bounded by **13 edge switches** ($E_1, E_2, \dots, E_{13}$) and **12 gate passages** ($P_1, P_2, \dots, P_{12}$). Rather than searching for gates via unconstrained thresholding, [`src/segmentation.py`](../src/segmentation.py) enforces the physical coupling between board rotation and centripetal loading on the **leading shank** (`shank_l` for Regular, `shank_r` for Goofy):

1. **Edge Switches ($E_k$)**: Identified as a strictly alternating sequence of 13 positive and negative local extrema on the $1.0\text{ Hz}$ filtered roll angular velocity $\omega_y(t)$. Each peak corresponds to the instant of maximum roll rate during edge-to-edge inversion (unweighting and board flat-base transition).
2. **Gate Passages ($P_k$)**: Within each bounded turn interval $[E_k, E_{k+1}]$, the athlete reaches maximum turn curvature near the gate stub. This manifests as a local extremum of opposite polarity on the $1.0\text{ Hz}$ mediolateral acceleration $a_z(t)$ (local minimum when $\omega_y(E_k) > 0$, local maximum when $\omega_y(E_k) < 0$).

![Full Run Turn Segmentation](assets/fig02_turn_segmentation_overview.png)

### Four-Phase Temporal Decomposition
Each turn $k \in \{1, \dots, 12\}$ is decomposed into two functional sub-phases:
- **Entry Phase ($T_1 = t_{P_k} - t_{E_k}$)**: From initial edge switch $E_k$ to gate passage $P_k$ (edge engagement, line initiation above the fall line, and progressive board bending).
- **Exit Phase ($T_2 = t_{E_{k+1}} - t_{P_k}$)**: From gate passage $P_k$ to the subsequent edge switch $E_{k+1}$ (unloading, elastic rebound, and cross-under/cross-over preparation).
- **Stance Polarity**: Because Turn 1 of the giant slalom setup turns to the rider's right, **Regular** athletes (left foot forward) initiate the run on their **Backside** (heelside) edge, whereas **Goofy** athletes (right foot forward) initiate on their **Frontside** (toeside) edge.

![Backside vs Frontside Turn Decomposition](assets/fig03_backside_vs_frontside_grid.png)

---

## 2. High-Speed Video Ground-Truth Validation (250 fps Kinovea)

Synchronized $250\text{ fps}$ video recordings (calibrated in Kinovea) were captured across the central camera sector for subjects `atleta_03` (World Cup Pro) and `atleta_04`, `05`, `06` (Amateurs). 

- In professional carving (`atleta_03`, shown in **Figure 3** above), the IMU-derived gate passage $P_k$ aligns with the optical gate crossing within **$\Delta t = +63\text{ ms}$** on Backside and **$\Delta t = +110\text{ ms}$** on Frontside.
- Across the cohort, edge-switch timing $E_k$ achieves a Mean Absolute Error of **$96.4\text{ ms}$** ($\sim 12$ samples at $128\text{ Hz}$).
- In lower-level amateurs, a systematic biomechanical lag appears between optical gate passage and peak mediolateral acceleration $a_z$: while professionals reach peak carving load *at* the gate ($\tau = T_1 / T_{\text{tot}} \approx 45\text{–}47\%$), amateurs cross the gate before engaging the edge and undergo peak compression hundreds of milliseconds *below* the gate while skidding sideways.

---

## 3. Outlier Rejection Protocol

Evaluating all 143 raw segmented turns across the 6 OPAL athletes (12 runs) revealed **6 anomalous turns** with total duration $T_{\text{tot}} \ge 4.0\text{ s}$ (compared to the normal giant slalom range of $1.3\text{ – }3.2\text{ s}$):

| Athlete | Category | Trial | Turn # | Edge | Duration ($T_{\text{tot}}$) | Physical Cause |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| `atleta_06` | Amateur | `discesa_1` | 12 | Frontside | **15.34 s** | Loss of control, fall, and complete stop before finish |
| `atleta_06` | Amateur | `discesa_2` | 6 | Frontside | **9.24 s** | Mid-course fall and recovery |
| `atleta_06` | Amateur | `discesa_2` | 7 | Backside | **4.90 s** | Slow re-entry immediately following Turn 6 fall |
| `atleta_05` | Amateur | `discesa_1` | 12 | Frontside | **4.84 s** | Post-finish braking glide included in window |
| `atleta_05` | Amateur | `discesa_2` | 11 | Backside | **4.55 s** | Wide defensive skid near course exit |
| `atleta_04` | Amateur | `discesa_2` | 12 | Backside | **4.08 s** | Late exit braking at final gate |

> **Consistency with Thesis Benchmarks**: Including the 6 fall/stop outliers artificially inflates Amateur Frontside duration to $3.44 \pm 2.39\text{ s}$. Applying the $T_{\text{tot}} < 4.0\text{ s}$ filter yields **$2.75 \pm 0.34\text{ s}$**, matching the reference value reported in Table 8 of the thesis (**$2.73 \pm 0.46\text{ s}$**). All statistical tests below are computed on the cleaned dataset ($N = 137$ turns: 72 Pro, 65 Amateur).

---

## 4. World Cup Pro vs. Amateur Statistical Benchmark (ANOVA)

One-way Analysis of Variance (`scipy.stats.f_oneway`) across the $N = 137$ valid turns demonstrates highly significant separation across all temporal and dynamic metrics:

![Pro vs Amateur Boxplots](assets/fig04_pro_vs_amateur_anova.png)

| Parameter | World Cup Pro ($N=72$) | Amateurs ($N=65$) | Difference ($\Delta$) | One-Way ANOVA ($F$, $p$-value) |
| :--- | :---: | :---: | :---: | :--- |
| **Total Turn Duration ($T_{\text{tot}}$)** | **$1.72 \pm 0.48\text{ s}$** | **$2.46 \pm 0.60\text{ s}$** | $-0.74\text{ s}$ ($-30.1\%$) | $F = 63.64,\; p = 7.67 \times 10^{-13}$ *** |
| **Gate Entry Phase ($T_1$)** | **$0.79 \pm 0.45\text{ s}$** | **$1.06 \pm 0.48\text{ s}$** | $-0.27\text{ s}$ ($-25.5\%$) | $F = 11.90,\; p = 7.58 \times 10^{-4}$ *** |
| **Gate Exit Phase ($T_2$)** | **$0.93 \pm 0.40\text{ s}$** | **$1.40 \pm 0.58\text{ s}$** | $-0.47\text{ s}$ ($-33.6\%$) | $F = 30.70,\; p = 1.97 \times 10^{-7}$ *** |
| **Peak Roll Rate ($|\omega_y|$)** | **$1.91 \pm 0.57\text{ rad/s}$** | **$1.58 \pm 0.40\text{ rad/s}$** | $+0.33\text{ rad/s}$ ($+20.9\%$) | $F = 15.77,\; p = 1.13 \times 10^{-4}$ *** |
| **Backside Duration ($T_{\text{tot, BS}}$)** | **$1.74 \pm 0.43\text{ s}$** | **$2.39 \pm 0.50\text{ s}$** | $-0.65\text{ s}$ ($-27.2\%$) | $p < 0.001$ *** |
| **Frontside Duration ($T_{\text{tot, FS}}$)** | **$1.70 \pm 0.52\text{ s}$** | **$2.75 \pm 0.34\text{ s}$** | $-1.05\text{ s}$ ($-38.2\%$) | $p < 0.001$ *** |

---

## 5. Mechanics of Elastic Recoil vs. Energy Dissipation

A key biomechanical question is *where* within the turn cycle professional athletes generate elastic board rebound (*whip effect*) instead of dissipating kinetic energy through snow friction. Evaluating the first time derivatives of the filtered shank dynamics across $T_1$ and $T_2$ reveals the underlying mechanism:

| Dynamic Derivative Metric | Turn Phase | World Cup Pro | Amateurs | $\Delta$ % | ANOVA $p$-value |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Lateral Jerk ($|da_z/dt|$)** | **$T_1$ (Pre-Gate)** | **$7.62 \pm 4.38\text{ m/s}^3$** | **$5.43 \pm 1.96\text{ m/s}^3$** | **$+40.5\%$** | $p = 3.30 \times 10^{-4}$ *** |
| **Lateral Jerk ($|da_z/dt|$)** | **$T_2$ (Post-Gate)** | **$6.42 \pm 3.94\text{ m/s}^3$** | **$4.92 \pm 2.26\text{ m/s}^3$** | **$+30.7\%$** | $p = 8.20 \times 10^{-3}$ ** |
| **Roll Angular Accel. ($|\alpha_y| = |d\omega_y/dt|$)** | **$T_1$ (Pre-Gate)** | **$4.07 \pm 1.53\text{ rad/s}^2$** | **$3.29 \pm 1.35\text{ rad/s}^2$** | **$+23.8\%$** | $p = 2.15 \times 10^{-3}$ ** |
| **Roll Angular Accel. ($|\alpha_y| = |d\omega_y/dt|$)** | **$T_2$ (Post-Gate)** | **$4.31 \pm 1.54\text{ rad/s}^2$** | **$3.48 \pm 1.50\text{ rad/s}^2$** | **$+23.9\%$** | $p = 1.97 \times 10^{-3}$ ** |

### Physical Interpretation
1. **Elastic Energy Storage Happens in $T_1$ (Above the Fall Line)**:
   The most pronounced dynamic difference is the **entry lateral jerk ($|da_z/dt|$ in $T_1$)**, which is **+40.5% higher** in World Cup athletes ($p = 0.00033$). Rather than waiting for gravity to pull them down the fall line, professional riders aggressively engage the steel edge and bend the board into a reverse-camber arc *before* reaching the gate stub, storing elastic potential energy ($U = \frac{1}{2}k\Delta x^2$) up to the turn apex $P_k$.
2. **Catapult Release in $T_2$ ($|\alpha_y|$ Peaks at Turn Exit)**:
   Immediately after clearing the gate ($P_k$), the professional unweights the board rapidly (`jerk_t2` $+30.7\%$). Released from normal load, the flexed snowboard snaps back toward its neutral camber, accelerating the shank into the next edge switch ($E_{k+1}$) with a peak roll angular acceleration of **$4.31\text{ rad/s}^2$** (higher in $T_2$ than in $T_1$).
3. **Why Amateurs Skid in $T_2$ ($1.40\text{ s}$ vs. $0.93\text{ s}$)**:
   Amateurs exhibit a low loading rate in $T_1$ ($5.43\text{ m/s}^3$), drifting down the fall line on a relatively flat board. Arriving late and fast underneath the gate, they are forced to push the rear leg sideways during $T_2$, spending $1.40\text{ s}$ in a frictional skid that dissipates mechanical energy as snow chatter rather than elastic rebound.

---

## 6. Stance Stratification (Regular vs. Goofy) & Simpson's Paradox

Pooling all 137 turns naively by stance suggests that Regular riders complete turns faster than Goofy riders ($1.88 \pm 0.53\text{ s}$ vs. $2.25 \pm 0.71\text{ s}$, $p = 0.0007$). However, cross-tabulating stance against skill category exposes a classic **Simpson's Paradox** driven by sample imbalance:
- The **Regular** sub-cohort contains 2 Professionals (`atleta_01`, `03`) and 1 Amateur (`atleta_06`) $\rightarrow$ **73% Pro turns**.
- The **Goofy** sub-cohort contains 1 Professional (`atleta_02`) and 2 Amateurs (`atleta_04`, `05`) $\rightarrow$ **66% Amateur turns**.

When stratified within skill level, stance differences vanish completely:

| Within-Group Comparison | Regular | Goofy | ANOVA $p$-value | Conclusion |
| :--- | :---: | :---: | :---: | :--- |
| **World Cup Pro — $T_{\text{tot}}$** | $1.74 \pm 0.23\text{ s}$ ($N=48$) | $1.67 \pm 0.77\text{ s}$ ($N=24$) | $p = 0.583$ (ns) | Invariant to stance |
| **World Cup Pro — $T_1$ Entry** | $0.82 \pm 0.35\text{ s}$ | $0.73 \pm 0.60\text{ s}$ | $p = 0.469$ (ns) | Invariant to stance |
| **World Cup Pro — $T_2$ Exit** | $0.92 \pm 0.36\text{ s}$ | $0.94 \pm 0.47\text{ s}$ | $p = 0.883$ (ns) | Invariant to stance |
| **World Cup Pro — Peak $|\omega_y|$** | $1.92 \pm 0.55\text{ rad/s}$ | $1.89 \pm 0.62\text{ rad/s}$ | $p = 0.918$ (ns) | Invariant to stance |
| **Amateurs — $T_{\text{tot}}$** | $2.25 \pm 0.86\text{ s}$ ($N=18$) | $2.55 \pm 0.45\text{ s}$ ($N=47$) | $p = 0.073$ (ns) | Non-significant at $\alpha=0.05$ |

This confirms that elite carving kinematics are laterally symmetric and validates the stance-adaptive sign convention implemented in `detect_turns_and_gates`.
