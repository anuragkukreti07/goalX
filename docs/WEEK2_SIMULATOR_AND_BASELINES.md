# GoalX Week 2 — Projective Camera-Frustum Simulator & Causal Kinematic Baselines

**Branch:** `feat/offscreen-research`  
**Preflight Commit (Part A):** `321e2f3` (`research: correct data provenance and synchronization reporting`)  
**Experiment Config:** `research/real_data/configs/week2_benchmark.json` (`week2_projective_fov_kinematic_baselines_v1`, seed `202602`)  
**Scope:** Strictly Week 2 — synthetic projective broadcast camera-frustum simulator, 4-class missingness taxonomy, causal training-free kinematic baseline ladder (`B0–B4`), match-level evaluation splits, leakage tests, and visual diagnostics. No neural learning, no tactical/team-shape estimators, no identity/re-entry inference.

---

## 1. Epistemic Boundary: Synthetic Simulator vs. Empirical Constraints

| Property | Empirical Evidence Available Locally | Synthetic Modeling Assumption |
|---|---|---|
| Visible player counts | SoccerNet GSR `SNGS-021` (30 s, 750 frames): `min=10`, `median=15.0`, `mean=14.31`, `max=17` visible players/frame | `medium_broadcast` policy (`hfov ∈ [36°, 48°]`, gantry height `36 m`, offset `26 m`) yields `median=16.0`, `mean=14.27–15.66` in-FOV players across all 10 matches |
| Horizontal & vertical visible span | `SNGS-021` player bounding spans (lower bound on true FOV): X-span `p10=28.3 m`, `median=33.0 m`, `p90=41.2 m`, `max=54.3 m`; Y-span `median=53.7 m`, `p90=56.5 m` | Projective trapezoid width ~`45–60 m` at pitch center, wider at far touchline than near touchline (`mean_frustum_area_m2 ≈ 2,189–2,415 m²`) |
| Ball-to-viewport lag | `SNGS-021` ball-to-visible-centroid distance: `median=10.9 m`, `p90=20.2 m` | Causal first-order pan/zoom lag filter (`tau_pan=0.50 s`, `tau_zoom=1.20 s`, `dead_zone=3.0 m`) + Gaussian aim/zoom jitter |
| Camera calibration / lens intrinsics | **NOT available** in local `SNGS-021` (`calibration.jsonl` contains only pitch-line polylines, no intrinsics/extrinsics or FOV polygons) | **Synthetic pinhole/PTZ model**; NOT physically calibrated to stadium lenses |
| In-FOV detector misses | Not measured on DFL/Metrica (no paired broadcast video) | Independent two-state Markov dropout (`miss_rate=0.05`, `mean_burst_steps=3.0`) explicitly **not** labeled as true visual occlusion |

> **Important disclaimer:** The camera simulator is **synthetic** and weakly bounded by `SNGS-021` visible-player lower bounds. No claim of physical broadcast camera calibration is made. Full-pitch ball positions drive the synthetic camera generator strictly causally (`<= t`); they are never passed to any off-screen baseline.

---

## 2. Projective Camera Geometry (`research/real_data/visibility/camera.py`)

### Canonical Pitch Coordinate Convention
- Canonical GoalX pitch: origin `(0, 0)` at top-left, `+x` left-to-right (`[0, L]`, typically `105 m`), `+y` top-to-bottom (`[0, W]`, typically `68 m`), right-handed `+z` downward into the pitch plane (`z = 0`).
- Each match uses its metadata pitch dimensions (`pitch_length_m`, `pitch_width_m`) rather than hard-coding `105 × 68 m`.

### Camera Model & Matrix Convention
A main-stand gantry camera sits at `C = [L/2, W + cam_sideline_offset_m, -cam_height_m]^T` (default `cam_height_m = 36.0 m`, `cam_sideline_offset_m = 26.0 m`, aspect ratio `16:9`) looking toward pitch aim point `A = [aim_x, aim_y, 0]^T`. With right-handed camera basis `R = [r; d; f] ∈ SO(3)`, translation `t = -R C`, and normalized intrinsics `K = diag(fx, fy, 1)` where `fx = 1 / tan(hfov / 2)` and `fy = fx * aspect_ratio`:

```text
H_pitch_to_img = K [R[:, 0], R[:, 1], t]   ∈ R^{3×3}
[u·w, v·w, w]^T = H_pitch_to_img [x, y, 1]^T
H_img_to_pitch = inv(H_pitch_to_img)
```

- Visible points satisfy `w > 0`, `u ∈ [-1, 1]`, `v ∈ [-1, 1]`.
- Mapping the 4 normalized viewport corners `(-1, -1), (1, -1), (1, 1), (-1, 1)` through `H_img_to_pitch` yields the **unclipped projective trapezoid** `unclipped_polygon_pitch`, which is clipped via exact Sutherland–Hodgman clipping to `[0, L] × [0, W]` for `visible_polygon_pitch` (used for pitch-area metrics and plotting).
- **Degeneracy guards:** `validate_homography` explicitly raises `ValueError` on non-finite entries, `|det| < 1e-12`, or `cond(H) > 1e8`. `visible_ground_polygon` checks positive camera depth (`w_fwd > 0`) for all 4 corners and rejects grazing views intersecting above the horizon.
- **Unclipped-viewport visibility fix:** Visibility membership tests `unclipped_polygon_pitch` rather than the pitch-clipped polygon so players legitimately standing slightly outside pitch lines (e.g., goalkeepers at `x = -0.2 m` inside the goal mouth or throw-in takers) remain `visible_and_detected` when inside the camera lens instead of being misclassified as off-screen.

### Synthetic Camera Policies (`research/real_data/visibility/policies.py`)
All 4 policies update causally at **25 Hz** (`alpha = 1 - exp(-dt / tau)`) with a dead-zone around the current aim, smooth penalty-box zoom tightening, and deterministic per-step seeded jitter:

| Policy ID | HFOV Range (default) | `tau_pan` / `tau_zoom` | Dead-zone | Aim / Zoom Jitter | J03WMX Median In-FOV | J03WMX Off-Screen % | Mean Pitch Area |
|---|---|---|---|---|---:|---:|---:|
| `tight_follow` | `26°–36°` (`31°`) | `0.35 s / 0.90 s` | `2.0 m` | `0.15 m / 0.10°` | `12.0` | `46.39%` | `1,448.0 m²` |
| `medium_broadcast` (primary) | `36°–48°` (`42°`) | `0.50 s / 1.20 s` | `3.0 m` | `0.20 m / 0.15°` | `16.0` | `30.75%` | `2,285.8 m²` |
| `wide_tactical` | `52°–64°` (`58°`) | `0.60 s / 1.50 s` | `4.0 m` | `0.15 m / 0.10°` | `20.0` | `15.30%` | `3,579.0 m²` |
| `high_lag_broadcast` | `34°–46°` (`40°`) | `1.20 s / 2.20 s` | `5.0 m` | `0.35 m / 0.25°` | `16.0` | `32.07%` | `2,148.3 m²` |
| Legacy rect `45×54 m` (`mask.py` ref) | Non-projective box | `0 s` (no lag) | `0 m` | `0` | `12.0` (P1) | — | `2,430.0 m²` |

---

## 3. Visibility & Missingness Taxonomy (`research/real_data/visibility/visibility_sim.py`)

Every `(frame, athlete)` state is classified into exactly one of four mutually exclusive categories:
1. `visible_and_detected`: valid GT inside `unclipped_polygon_pitch`, detected (`obs_xy = gt_xy`).
2. `in_fov_detector_miss`: valid GT inside `unclipped_polygon_pitch`, dropped by the independent Markov synthetic detector-dropout process (`obs_xy = NaN`; **not** labeled as true visual occlusion).
3. `camera_excluded_offscreen`: valid GT strictly outside `unclipped_polygon_pitch` (`obs_xy = NaN`).
4. `unknown_or_unavailable`: no valid GT at this timestamp (bench/substituted/source gap; `obs_xy = NaN`).

Hidden ground truth is stripped from `obs_xy` before entering any baseline predictor and stored strictly on the evaluation side.

---

## 4. Causal Training-Free Kinematic Baseline Ladder (`research/real_data/baselines/kinematic.py`)

All methods operate causally at **5 Hz** (`dt = 0.2 s`, variable-`dt` supported) on `obs_xy[:t+1]` only and emit standardized `PredictionRecord` objects (`baselines/contract.py`) with `CausalProvenance`, `evidence_age_s`, PSD covariance, and `existence_assumed=True`.

- **B0 (`B0_abstain`)**: Outputs observed position when `visible_and_detected` and abstains (`mean_xy=None`, `abstained=True`) whenever unobserved (`0%` off-screen coverage, `0%` hallucination risk).
- **B1 (`B1_last_observed`)**: Holds last observed position `p_last` with isotropic diffusion covariance `Sigma(age) = (sigma_obs^2 + 2 D * age) I_2`.
- **B2 (`B2_windowed_damped_cv`)**: Causal exponentially weighted OLS velocity `v_hat` over trailing window `W` (trimmed at any internal gap `> 1.0 s`, clamped to `max_speed=11 m/s` and `max_accel=6 m/s^2`), extrapolated with exponential damping `psi(age) = (1 - exp(-gamma * age)) / gamma`:
  - `mu(age) = p_last + v_hat * psi(age)`
  - `Sigma(age) = (sigma_obs^2 + (sigma_v * psi(age))^2 + q_pos * age^2) I_2`
- **B3 (`B3_ou_kalman`)**: Exact continuous-time 2D Ornstein–Uhlenbeck velocity state-space Kalman filter:
  - State: `s_t = [p_x, p_y, v_x, v_y]^T`, SDE per axis: `dp = v dt`, `dv = -theta v dt + sigma_a dW_t`, observation `z_t = [p_x, p_y]^T + eps_t`, `eps_t ~ N(0, sigma_meas^2 I_2)`.
  - Closed-form variable-`dt` transition `F(dt)` and exact integrated covariance `Q(dt)` (`ou_discrete_matrices`), with Joseph-form measurement updates and guaranteed PSD projection.
- **B4 (`B4_ou_kalman_fov_complement`)**: Conditions B3's predictive Gaussian `N(mu_t, Sigma_t)` on the feasible off-screen complement `([-2, L+2] × [-2, W+2]) \ V_t_unclipped` via 3-component defensive mixture importance sampling (`50%` target Gaussian, `35%` `2.5x`-inflated Gaussian, `15%` uniform over extended pitch apron) and systematic resampling to `M = 256` equally weighted particles.
  - **Explicit oracle disclosure:** `uses_oracle_visibility_category = True`. B4 receives the experiment's synthetic visibility category ONLY to distinguish `camera_excluded_offscreen` from `in_fov_detector_miss`.
  - **Strict guard:** `in_fov_detector_miss` states are NEVER conditioned on the FOV complement; they remain identical to B3's unconditioned Gaussian inside the viewport.

---

## 5. Evaluation Protocol, Tuning Discipline & Metrics

- **Primary (DFL 7-Match LOMO):** 7 leave-one-match-out folds. For each fold, `B1/B2/B3` hyperparameters are selected strictly on the 6 training matches by minimizing match-mean off-screen Energy Score (`age <= 10 s`). Across all 7 folds, tuning selected `B2: (W=0.6, gamma=0.35, q=0.6)` and `B3: (theta=0.35, sigma_a=2.0, sigma_meas=0.25)` unanimously, while `B1` selected `D=3.0` (4 folds) or `D=6.0` (3 folds).
- **Secondary (Fortuna Düsseldorf Grouped Sensitivity):** Holds all 5 Fortuna Düsseldorf home matches (`J03WOH, J03WOY, J03WPY, J03WQQ, J03WR9`) together vs. the 2 non-Fortuna matches (`J03WMX, J03WN1`) in both train→test directions. Small-sample sensitivity check only, not population-level statistical evidence.
- **External (Metrica Sports Zero-Shot):** Evaluates the DFL consensus parameters (`B1: D=3.0`, `B2: W=0.6, gamma=0.35, q=0.6`, `B3: theta=0.35, sigma_a=2.0, sigma_meas=0.25`) on all 3 Metrica matches (`Sample_Game_1`, `Sample_Game_2`, `Sample_Game_3`) with zero tuning on Metrica.
- **Metrics:** Match-level aggregation (`mean ± std` across matches; never claiming frame-level statistical significance). Includes MDE, episode FDE, horizon-stratified error (`0.4, 1.0, 2.0, 3.0, 5.0, 8.0 s`), Energy Score (2D CRPS, proper across both Gaussians and particles), exact Gaussian NLL (`B1–B3`), explicitly defined Silverman-bandwidth 2D KDE NLL on `Pitch \ V_t` (`kde_nll_nats` for `B4`), 50%/80%/90% HDR coverage & area (exact chi-square ellipses for Gaussians; non-convex grid-KDE HDR for `B4`), point & sample FOV violation rates, outside-pitch rate, and step-speed `> 12 m/s` diagnostic.

---

## 6. Benchmark Results (`medium_broadcast`, `age <= 10 s`)

### 6.1 Primary: DFL 7-Match Leave-One-Match-Out (`camera_excluded_offscreen`)

| Method | Coverage | MDE (m) | FDE (m) | Energy Score (m) | NLL (nats) | 90% HDR Cov / Area | Point / Sample FOV Viol | Outside Pitch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_abstain` | `0.00%` | — | — | — | — | — | — | — |
| `B1_last_observed` | `99.07%` | `7.20 ± 0.51` | `9.51 ± 0.80` | `5.27 ± 0.36` | `6.18 ± 0.16` (Gauss) | `86.2%` / `528 m²` | `19.9%` / `19.6%` | `0.39%` |
| `B2_windowed_damped_cv` | `99.07%` | `4.81 ± 0.36` | `7.07 ± 0.59` | **`3.55 ± 0.24`** | **`5.19 ± 0.19`** (Gauss) | `93.3%` / `363 m²` | `3.6%` / `12.8%` | `0.96%` |
| `B3_ou_kalman` | `99.07%` | `4.94 ± 0.38` | `7.19 ± 0.61` | `3.84 ± 0.20` | `5.41 ± 0.19` (Gauss) | `99.0%` / `842 m²` | `3.6%` / `14.9%` | `0.93%` |
| `B4_ou_kalman_fov_complement`* | `99.07%` | **`4.80 ± 0.31`** | `7.45 ± 0.57` | `3.74 ± 0.19` | `5.39 ± 0.07` (KDE) | `97.3%` / `521 m²` | **`0.16%`** / **`0.00%`** | **`0.14%`** |

*\*`B4` uses `uses_oracle_visibility_category=True`.*

#### DFL LOMO Horizon-Stratified MDE (m, match mean ± std)

| Horizon | `B1` | `B2` | `B3` | `B4` |
|---:|---:|---:|---:|---:|
| `0.4 s` | `0.83 ± 0.06` | **`0.21 ± 0.02`** | `0.26 ± 0.03` | `0.31 ± 0.02` |
| `1.0 s` | `2.13 ± 0.15` | **`0.72 ± 0.06`** | `0.81 ± 0.07` | `0.86 ± 0.05` |
| `2.0 s` | `4.15 ± 0.28` | **`1.94 ± 0.15`** | `2.06 ± 0.16` | `2.12 ± 0.15` |
| `3.0 s` | `5.98 ± 0.40` | **`3.32 ± 0.24`** | `3.47 ± 0.25` | `3.52 ± 0.22` |
| `5.0 s` | `9.01 ± 0.58` | **`6.04 ± 0.40`** | `6.20 ± 0.42` | `6.13 ± 0.37` |
| `8.0 s` | `12.15 ± 0.87` | `9.24 ± 0.72` | `9.39 ± 0.74` | **`8.89 ± 0.53`** |

### 6.2 DFL LOMO `in_fov_detector_miss` (Negative Control for FOV-Complement Guard)

| Method | Coverage | MDE (m) | Energy Score (m) | Gaussian NLL (nats) | 90% HDR Cov / Area |
|---|---:|---:|---:|---:|---:|
| `B0_abstain` | `0.00%` | — | — | — | — |
| `B1_last_observed` | `99.97%` | `1.15 ± 0.05` | `1.10 ± 0.08` | `3.40 ± 0.26` | `98.9%` / `76.0 m²` |
| `B2_windowed_damped_cv` | `99.97%` | **`0.46 ± 0.03`** | `0.48 ± 0.02` | `1.54 ± 0.02` | `99.0%` / `19.3 m²` |
| `B3_ou_kalman` | `99.97%` | `0.51 ± 0.03` | **`0.48 ± 0.02`** | **`1.39 ± 0.05`** | `99.1%` / `20.8 m²` |
| `B4_ou_kalman_fov_complement`* | `99.97%` | `0.51 ± 0.03` | `0.48 ± 0.02` | `1.39 ± 0.05` | `99.1%` / `20.8 m²` |

`B4` matches `B3` identically on `in_fov_detector_miss`, verifying that in-FOV missed players are never pushed outside the viewport.

### 6.3 Secondary: Fortuna Düsseldorf Grouped Sensitivity (Small-Sample Check)

| Split Direction | `B1` MDE / ES | `B2` MDE / ES | `B3` MDE / ES | `B4` MDE / ES (FOV viol) |
|---|---:|---:|---:|---:|
| Train 2 non-Fortuna → Test 5 Fortuna | `7.43 / 5.43 m` | `4.94 / 3.65 m` | `5.09 / 3.92 m` | `4.90 / 3.81 m` (`0.0%`) |
| Train 5 Fortuna → Test 2 non-Fortuna | `6.63 / 4.87 m` | `4.46 / 3.32 m` | `4.57 / 3.63 m` | `4.55 / 3.58 m` (`0.0%`) |

### 6.4 External: Metrica Sports 3-Match Zero-Shot (`camera_excluded_offscreen`, no Metrica tuning)

| Method | MDE (m) | FDE (m) | Energy Score (m) | 8.0 s MDE (m) | 90% HDR Cov / Area | Sample FOV Viol |
|---|---:|---:|---:|---:|---:|---:|
| `B1_last_observed` | `6.50 ± 0.17` | `8.52 ± 0.27` | `4.76 ± 0.12` | `11.03 ± 0.34` | `84.7%` / `363 m²` | `18.41%` |
| `B2_windowed_damped_cv` | **`4.18 ± 0.04`** | **`6.14 ± 0.14`** | **`3.16 ± 0.04`** | `8.18 ± 0.09` | `95.3%` / `354 m²` | `13.03%` |
| `B3_ou_kalman` | `4.30 ± 0.04` | `6.26 ± 0.14` | `3.50 ± 0.04` | `8.32 ± 0.11` | `99.5%` / `817 m²` | `15.15%` |
| `B4_ou_kalman_fov_complement`* | `4.28 ± 0.12` | `6.72 ± 0.20` | `3.45 ± 0.06` | **`7.99 ± 0.23`** | `98.3%` / `494 m²` | **`0.00%`** |

### 6.5 Camera Policy Sensitivity (`DFL-MAT-J03WMX`)

| Policy | Off-Screen % | `B3` MDE / ES / Sample FOV Viol | `B4` MDE / ES / Sample FOV Viol |
|---|---:|---:|---:|
| `tight_follow` | `46.39%` | `5.65 / 4.24 m / 10.6%` | `5.53 / 4.18 m / 0.0%` |
| `medium_broadcast` | `30.75%` | `4.89 / 3.77 m / 13.2%` | `4.85 / 3.74 m / 0.0%` |
| `wide_tactical` | `15.30%` | `3.74 / 3.20 m / 17.0%` | `3.94 / 3.20 m / 0.0%` |
| `high_lag_broadcast` | `32.07%` | `4.76 / 3.75 m / 15.3%` | `4.75 / 3.71 m / 0.0%` |

---

## 7. Visual Diagnostics & Candid Failure Cases

All 7 visual diagnostics were generated under Git-ignored `data/external/normalized/week2_outputs/plots/`:
1. `01_projective_frustum_dfl_j03wmx.png` — DFL `J03WMX` projective trapezoid with distinct visible, in-FOV-miss, and off-screen markers.
2. `02_projective_frustum_metrica_g1.png` — Metrica `Sample_Game_1` projective trapezoid verifying cross-dataset coordinate consistency.
3. `03_camera_pan_zoom_lag.png` — 45 s causal camera pan lag behind ball X and smooth penalty-box zoom tightening.
4. `04_offscreen_distribution_b3_vs_b4.png` — B3 90% Gaussian ellipse spilling into `V_t` vs. B4 `M=256` particles cleanly carved out at the frustum boundary.
5. `05_episode_b1_b4_comparison.png` — 3.0 s exit/re-entry trajectory (`DFL-OBJ-J01BGM`, `9.3 m` displacement), including the subtle pre-re-entry boundary repulsion effect on B4 right before the camera sweeps back over the player.
6. `06_failure_case_offscreen_turn.png` — **Candid failure case:** `DFL-OBJ-J01APO` executes an unobserved `36.3 m` transition sprint over `6.4 s`; all single-player kinematic baselines (`B2=22.8 m`, `B3=24.1 m`, `B4=25.4 m`) decay toward midfield while the player reaches the opposite box. This quantifies why pure kinematics cannot resolve tactical counter-attack runs and establishes the target gap for Week 4.
7. `07_horizon_error_and_calibration.png` — Horizon-stratified DFL LOMO MDE and empirical HDR calibration-vs-sharpness comparison.

---

## 8. Known Limitations & Candid Observations

1. **Grid boundary hit on `B2` and `B3`:** In Week 2's coarse grid, `B3` unanimously chose the lowest acceleration-noise candidate (`sigma_a = 2.0 m/s^{3/2}`), leaving `B3` noticeably over-dispersed at long horizons (`99.0%` empirical 90%-HDR coverage with `842 m²` area vs. `B2`'s sharper `363 m²` and lower Energy Score `3.55 m` vs. `3.84 m`). Expanding the `sigma_a` grid downward in Week 3/4 will tighten `B3`/`B4` probabilistic sharpness.
2. **Short-horizon boundary repulsion in `B4`:** Right after a player exits the viewport (`0.4–2.0 s`), truncating a Gaussian centered near the FOV edge shifts the posterior mean slightly away from the boundary (`B4` `0.4 s` MDE `0.31 m` vs. `B3` `0.26 m`), and under `wide_tactical` (`15.3%` off-screen, mostly hovering near the edge) or Metrica `Sample_Game_3`, this slightly raises mean point MDE even though `B4` eliminates all `13%–17%` sample FOV violations and wins decisively at long horizons (`8.0 s` MDE `8.89 m` DFL / `7.99 m` Metrica).
3. **Non-convex mean-in-hole (`0.16%` point FOV violation):** Even when `100%` of `B4` particles lie strictly outside `V_t` (`sample_fov_violation_rate = 0.00%`), the Euclidean mean of a split multimodal distribution around `V_t` can occasionally fall inside the convex camera hole (`0.16%` of cases) — confirming why downstream consumers must use the particle/KDE representation rather than collapsing to a point mean.
4. **Re-entry step-speed diagnostic (`~11%` > `12 m/s` on DFL offscreen):** At `eval_stride=2` (`0.4 s`), brief 1-frame visible re-observations occurring between two strided off-screen evaluations snap the filter state back to the observed location across `0.4 s`, producing implied speeds `> 12 m/s`; this reflects observation re-entry updates rather than internal prediction instability.
5. **Oracle visibility flag in `B4`:** Real broadcast video cannot deterministically separate `camera_excluded_offscreen` from `in_fov_detector_miss` without a detector + homography visibility model; `B4`'s `uses_oracle_visibility_category=True` flag keeps this assumption explicit.
6. **Small match sample:** 7 DFL matches (5 sharing Fortuna Düsseldorf) and 3 Metrica matches cannot support population-level significance claims.

---

## 9. Exact Reproduction Commands

```powershell
# 1. Run Week 2 unit, causality, geometry, and FOV-complement tests
.\.venv312\Scripts\python.exe -m pytest -v research/real_data/evaluation/test_week2.py

# 2. Run the full Week 2 benchmark (7 DFL LOMO + Fortuna grouped + 3 Metrica zero-shot + 4-policy check)
.\.venv312\Scripts\python.exe research/real_data/evaluation/week2_benchmark.py `
  --config research/real_data/configs/week2_benchmark.json `
  --normalized-root data/external/normalized `
  --out-dir data/external/normalized/week2_outputs

# 3. Generate all 7 diagnostic PNGs
.\.venv312\Scripts\python.exe research/real_data/evaluation/week2_plots.py `
  --results data/external/normalized/week2_outputs/week2_benchmark_results.json `
  --normalized-root data/external/normalized `
  --out-dir data/external/normalized/week2_outputs
```
