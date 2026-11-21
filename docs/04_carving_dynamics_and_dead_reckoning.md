# 04 — Carving Dynamics & Inertial Dead Reckoning

**[← Previous: 3D Joint Kinematics & MEKF](03_joint_kinematics_and_mekf.md)** | **[Back to Main README](../README.md)**

> **Module Scope** — [`src/dynamics.py`](../src/dynamics.py) and [`src/dead_reckoning.py`](../src/dead_reckoning.py). For the standalone 6-state MEKF orientation benchmark (`src/orientation_ekf.py`), see [`03_joint_kinematics_and_mekf.md`](03_joint_kinematics_and_mekf.md) and [`notebooks/07_orientation_ekf_benchmark.ipynb`](../notebooks/07_orientation_ekf_benchmark.ipynb).

---

## 1. World-Frame Carving Dynamics ([`src/dynamics.py`](../src/dynamics.py))

Without RTK-GPS on the glacier, downhill speed cannot be recovered safely by integrating forward acceleration alone. [`BodyDynamics`](../src/dynamics.py) combines centripetal carving relations with the known Val Senales Parallel Giant Slalom course spacing (`21 m` linear gate pitch, ~`22.5 m` curved arc length per turn):

1. **Inertial Load (G-Load):** Norm of filtered pelvis/trunk specific force divided by `g = 9.80665 m/s²`.
2. **Global Vertical Yaw Rate (`ω_yaw`):** Body angular velocity rotated into the world frame and projected onto gravity's vertical axis.
3. **Speed Prior & Turn-Window Centripetal Blending:** Dividing `a_c / ω_yaw` sample-by-sample diverges whenever `ω_yaw` crosses zero at edge switches. Instead, `BodyDynamics` integrates across central carving windows (`[25%, 75%]` of each turn) on the `~18°` slope; when at least two gates exist and average gate load reaches `mean_gate_g >= 1.55 G`, it blends `0.60 * v_cadence + 0.40 * v_centripetal` clipped to `[7.5, 18.0] m/s` (below `1.55 G`, it relies on `v_cadence` alone). It then adds high-pass downhill acceleration modulation (or a heuristic edging-roll fallback when `a_world` is flat). Note clearly that `v_cadence = L_arc / T_turn_mean` introduces partial coupling between estimated speed and turn duration in the absence of optical/GPS speed ground truth.

### Pro vs. Amateur Carving Signatures

![Advanced Carving Dynamics](assets/fig06_advanced_carving_dynamics.png)

Across all 6 OPAL athletes (13 runs, 156 turns), World Cup Pros pull higher G-loads at lower yaw angular velocities (**rail carving**), whereas Amateurs rotate faster in yaw under lower G-loads (**lateral skidding**), twist their upper torso farther (`trunk_board` ROM), and switch edges more slowly.

---

## 2. Drift-Bounded Dead Reckoning & Slip Angle ([`src/dead_reckoning.py`](../src/dead_reckoning.py))

Unconstrained double integration of lateral acceleration diverges quadratically (`0.5 * b_a * t² ≈ 40 m` over 40 s for a `0.05 m/s²` bias). With no RTK-GPS or surveyed gate coordinates available, hiding bias inside a lateral-position Kalman filter would claim observability the sensors cannot provide. [`InertialDeadReckoner`](../src/dead_reckoning.py) keeps every assumption explicit while reconstructing 3D piste tracks `(X_downhill, Y_drop, Z_lateral)`:

1. **Slope Sanity Check (`α_slope`):** At edge switches (`E_k`), lateral centripetal load passes through zero, tilting specific force by roughly the piste inclination (~18° nominal at Val Senales; cohort median `16.1°`). Posture variation adds scatter across runs, so `estimated_slope_deg` acts purely as a diagnostic check while projections use nominal `slope_deg = 18.0°` (`self.fs` is also auto-corrected from `dyn.time` when called with `fs=200.0` default on `128 Hz` data).
2. **Downhill & Vertical Drop:** Computes forward velocity `v_x = sqrt(max(v_CoM² - v_z², (0.5 * v_CoM)²))` and integrates downhill coordinate `X_piste` and vertical drop `Y_drop = -X_piste * tan(slope_deg)`.
3. **High-Pass Lateral Integration & Slip Angle:** Zero-phase high-pass filters remove sub-turn integration drift (`0.14 Hz` on lateral acceleration/velocity/displacement in `_integrate_lateral_highpass`, and `0.12 Hz` on slope-corrected board yaw `ψ_board`), yielding bounded `Z_piste` and the carving slip angle:

$$\beta_{\text{slip}}(t) = \psi_{\text{board}}(t) - \psi_{\text{vel}}(t)$$

![Dead Reckoning Bird's-Eye View and Slip Angle](assets/fig08_dead_reckoning_birdseye_and_slip.png)

Across all 13 runs, World Cup Pros maintain lower RMS slip angles than Amateurs (`16.8° ± 2.0°` vs. `25.9° ± 4.6°`, `p = 4.66e-3` via Mann-Whitney `U`, [`scripts/analyze_dead_reckoning.py`](../scripts/analyze_dead_reckoning.py)). Because `0.14 Hz` and `0.12 Hz` lie close to slower amateur turn cycles (`~0.20–0.35 Hz`), exact slip values carry cutoff sensitivity and remain comparative inertial metrics rather than surveyed ground truth.
