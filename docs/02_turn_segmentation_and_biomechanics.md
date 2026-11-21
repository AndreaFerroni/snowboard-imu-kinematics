# 02 — Turn Segmentation & Biomechanical Performance Analysis

**[← Previous: Spectral Analysis & Filtering](01_spectral_analysis_and_filtering.md)** | **[Back to Main README](../README.md)** | **[Next: 3D Joint Kinematics & MEKF →](03_joint_kinematics_and_mekf.md)**

---

## 1. Coupled Edge-Switch and Gate Segmentation

The Val Senales giant slalom course contains 12 central steady-state turns bounded by **13 edge switches (`E1..E13`)** and **12 central gate passages (`G1..G12`)**, flanked by short half-turns at the start (`B1`) and finish (`B14`). [`src/segmentation.py`](../src/segmentation.py) pairs board roll velocity with centripetal acceleration on the leading shank (`shank_l` for Regular, `shank_r` for Goofy):

1. **Edge Switches (`E_k`):** When 3D quaternions are available, `detect_turns_and_gates()` computes anatomical board edging roll (`compute_gravity_tilt` filtered at `1.0 Hz`) and differentiates it (inverting sign if needed to match `gyr_y` polarity); on synthetic trials without quaternions, it falls back directly to `1.0 Hz` filtered `gyr_y`. Alternating extrema are pruned (`>= 0.80 s` separation) and the highest-scoring 13-edge alternating race window (`expected_edges=13`, max step `5.0 s`) is selected—so 13 edge switches and 12 turns per run are a structural protocol constraint rather than an unconstrained peak count.
2. **Gate Passages (`G_k`):** Inside each interval `[E_k, E_{k+1}]`, peak turn curvature near the gate appears inside the central `[25%, 75%]` window as the opposite-polarity extremum on `1.0 Hz` mediolateral acceleration `a_z(t)` (local minimum when `ω_y(E_k) > 0`, local maximum when `ω_y(E_k) < 0`).
3. **Dual-Band 3D PCA (`extract_dual_band_turn_kinematics`):** Separately from turn detection, this helper runs 3D PCA on `1.5 Hz` angular velocity to recover steering rates (`v2`), edge-switch jerk, and high-frequency snow chatter (`v3`) without stance bias.

Reading raw `ω_y` alone failed on Goofy riders because `45°–55°` forward binding angles tilt sensor axes and skew left/right turn durations (`σ = 0.88 s`). Using quaternion-aligned board roll cuts Goofy scatter to `σ = 0.28 s` while keeping Regular timing intact.

![Full Run Turn Segmentation](assets/fig02_turn_segmentation_overview.png)

### Four-Phase Turn Decomposition
Each steady-state turn `k = 1..12` is divided at gate passage `G_k`:
- **Entry Phase (`T1 = t(G_k) - t(E_k)`):** From edge switch `E_k` to gate `G_k`, covering edge engagement above the fall line and turn initiation.
- **Exit Phase (`T2 = t(E_{k+1}) - t(G_k)`):** From gate `G_k` to the next edge switch `E_{k+1}`, covering unloading and transition to the next edge.
- **Stance Polarity (`Regular` vs. `Goofy`):** In the Val Senales race protocol (`trials_index.csv` / `segmentation.py`), Turn 1 engages the **Regular** rider's **Backside** (heelside) edge (`ω_y > 0`) and the **Goofy** rider's **Frontside** (toeside) edge (`ω_y < 0`), alternating thereafter. `detect_turns_and_gates` sets the expected first-edge sign directly from `stance`.

![Backside vs Frontside Turn Decomposition](assets/fig03_backside_vs_frontside_grid.png)

---

## 2. Verification Against 250 fps Video

Synchronized 250 fps video (calibrated in Kinovea) covered the middle camera sector for `atleta_03` (World Cup Pro) and amateurs `atleta_04`, `05`, and `06`:

- On professional runs (`atleta_03`, **Figure 3** above), IMU gate crossing `G_k` matches optical gate passage within **+63 ms** on Backside and **+110 ms** on Frontside.
- Across all video-covered runs, edge-switch timing `E_k` achieves a Mean Absolute Error of **96.4 ms** (~12 samples at 128 Hz).
- Video synchronization also reveals a timing lag in amateurs: Pros reach peak centripetal compression near the gate (`T1 / T_tot ≈ 45–47%`), whereas amateurs cross the gate before engaging the edge and reach maximum load hundreds of milliseconds *below* the gate while braking sideways.

---

## 3. Removing Fall and Braking Outliers (12-Run Baseline ANOVA)

Note on sample counts: The ANOVA tables below (Sections 3–6) preserve the 12-run baseline benchmark (where the earlier single-axis `gyr_y` run segmented 143 turns across the 12 baseline descents, leaving **N = 137** valid turns after excluding **6 turns >= 4.0 s** caused by falls or finish-area stops). With the quaternion-roll detector, all 12 turns per run are captured cleanly (`144` across the 12 baseline runs and `156` across all 13 OPAL runs). Because all turns come from just **N = 6** riders (3 Pro vs. 3 Amateur), turn-level `p`-values treat consecutive turns per rider as repeated observations rather than independent subjects.

| Athlete | Category | Trial | Turn # | Edge | Duration (`T_tot`) | Cause |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| `atleta_06` | Amateur | `discesa_1` | 12 | Frontside | **15.34 s** | Loss of balance, fall, and full stop |
| `atleta_06` | Amateur | `discesa_2` | 6 | Frontside | **9.24 s** | Mid-course fall and restart |
| `atleta_06` | Amateur | `discesa_2` | 7 | Backside | **4.90 s** | Slow recovery turn after Turn 6 fall |
| `atleta_05` | Amateur | `discesa_1` | 12 | Frontside | **4.84 s** | Finish-area braking glide inside window |
| `atleta_05` | Amateur | `discesa_2` | 11 | Backside | **4.55 s** | Wide skid near course exit |
| `atleta_04` | Amateur | `discesa_2` | 12 | Backside | **4.08 s** | Late exit braking at final gate |

> Keeping those 6 outlier turns inflates Amateur Frontside duration to `3.44 ± 2.39 s`. Filtering `T_tot < 4.0 s` yields **2.75 ± 0.34 s**, matching our earlier baseline benchmark (**2.73 ± 0.46 s**) and leaving **N = 137** steady-state turns (72 Pro, 65 Amateur).

---

## 4. World Cup Pro vs. Amateur ANOVA

One-way ANOVA (`scipy.stats.f_oneway`) over the `N = 137` turns separates Pros from Amateurs across timing and roll-rate variables:

![Pro vs Amateur Boxplots](assets/fig04_pro_vs_amateur_anova.png)

| Parameter | World Cup Pro (`N = 72`) | Amateurs (`N = 65`) | Difference | One-Way ANOVA (Turn-Level) |
| :--- | :---: | :---: | :---: | :--- |
| **Total Turn Duration (`T_tot`)** | **1.72 ± 0.48 s** | **2.46 ± 0.60 s** | -0.74 s (-30.1%) | `F = 63.64, p = 7.67e-13` *** |
| **Gate Entry (`T1`)** | **0.79 ± 0.45 s** | **1.06 ± 0.48 s** | -0.27 s (-25.5%) | `F = 11.90, p = 7.58e-4` *** |
| **Gate Exit (`T2`)** | **0.93 ± 0.40 s** | **1.40 ± 0.58 s** | -0.47 s (-33.6%) | `F = 30.70, p = 1.97e-7` *** |
| **Peak Roll Rate (`\|ω_y\|`)** | **1.91 ± 0.57 rad/s** | **1.58 ± 0.40 rad/s** | +0.33 rad/s (+20.9%) | `F = 15.77, p = 1.13e-4` *** |
| **Backside Duration** | **1.74 ± 0.43 s** | **2.39 ± 0.50 s** | -0.65 s (-27.2%) | `p < 0.001` *** |
| **Frontside Duration** | **1.70 ± 0.52 s** | **2.75 ± 0.34 s** | -1.05 s (-38.2%) | `p < 0.001` *** |

---

## 5. Entry Loading vs. Exit Speed

To see why gate exit `T2` differs more strongly between skill groups than entry `T1` (`0.93 s` vs. `1.40 s`), we inspect the first time derivatives of filtered `a_z` and `ω_y` on the leading shank (note: without strain gauges mounted directly on the snowboard, elastic board bending is inferred indirectly from tibial kinematics and scales naturally with higher Pro speed and turn frequency):

| Derivative Metric (Leading Shank) | Phase | World Cup Pro | Amateurs | Difference | ANOVA `p`-value |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Lateral Jerk (`\|da_z/dt\|`)** | `T1` (Pre-Gate) | **7.62 ± 4.38 m/s³** | **5.43 ± 1.96 m/s³** | **+40.5%** | `p = 3.30e-4` *** |
| **Lateral Jerk (`\|da_z/dt\|`)** | `T2` (Post-Gate) | **6.42 ± 3.94 m/s³** | **4.92 ± 2.26 m/s³** | **+30.7%** | `p = 8.20e-3` ** |
| **Roll Accel. (`\|dω_y/dt\|`)** | `T1` (Pre-Gate) | **4.07 ± 1.53 rad/s²** | **3.29 ± 1.35 rad/s²** | **+23.8%** | `p = 2.15e-3` ** |
| **Roll Accel. (`\|dω_y/dt\|`)** | `T2` (Post-Gate) | **4.31 ± 1.54 rad/s²** | **3.48 ± 1.50 rad/s²** | **+23.9%** | `p = 1.97e-3` ** |

1. **Higher Entry Loading Rate (`T1`):** Pros build lateral acceleration faster above the fall line (+40.5% higher `|da_z/dt|`), consistent with earlier edge engagement before reaching gate `G_k`.
2. **Faster Exit Transition (`T2`):** Past the gate, Pros switch edges at higher angular acceleration (**4.31 rad/s²**), consistent with unloading the edge cleanly into transition `E_{k+1}`.
3. **Longer Exit Braking in Amateurs:** Amateurs show lower loading rates in `T1` (`5.43 m/s³`) and spend longer (`1.40 s`) in `T2` braking below the gate.

---

## 6. Simpson's Paradox Between Regular and Goofy

Comparing all 137 turns solely by stance suggests Regular riders are faster than Goofy riders (`1.88 ± 0.53 s` vs. `2.25 ± 0.71 s`, `p = 0.0007`). Notice that these subgroup totals (`72` Pro and `65` Amateur) come from the legacy 12-run `gyr_y` segmentation run (`143` detected turns across non-uniform baseline counts before `>= 4.0 s` outlier removal). Checking skill distribution reveals classic **Simpson's Paradox** caused by group imbalance:
- **Regular** contains 2 Pros (`atleta_01`, `03`) and 1 Amateur (`atleta_06`) -> **73% Pro turns**.
- **Goofy** contains 1 Pro (`atleta_02`) and 2 Amateurs (`atleta_04`, `05`) -> **66% Amateur turns**.

Within each skill group, every stance difference disappears:

| Within-Group Comparison | Regular | Goofy | ANOVA `p`-value | Result |
| :--- | :---: | :---: | :---: | :--- |
| **World Cup Pro — `T_tot`** | `1.74 ± 0.23 s` (`N = 48`) | `1.67 ± 0.77 s` (`N = 24`) | `p = 0.583` (ns) | Stance-invariant |
| **World Cup Pro — `T1` Entry** | `0.82 ± 0.35 s` | `0.73 ± 0.60 s` | `p = 0.469` (ns) | Stance-invariant |
| **World Cup Pro — `T2` Exit** | `0.92 ± 0.36 s` | `0.94 ± 0.47 s` | `p = 0.883` (ns) | Stance-invariant |
| **World Cup Pro — Peak `\|ω_y\|`** | `1.92 ± 0.55 rad/s` | `1.89 ± 0.62 rad/s` | `p = 0.918` (ns) | Stance-invariant |
| **Amateurs — `T_tot`** | `2.25 ± 0.86 s` (`N = 18`) | `2.55 ± 0.45 s` (`N = 47`) | `p = 0.073` (ns) | Non-significant |

This confirms that elite carving kinematics are symmetric across stances.
