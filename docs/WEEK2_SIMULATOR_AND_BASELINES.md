# GoalX Week 2 — Projective Camera-Frustum Simulator & Causal Kinematic Baselines

- **Branch:** `feat/offscreen-research`
- **Preflight Commit (Part A):** `321e2f3` (`research: correct data provenance and synchronization reporting`)
- **Week 2 Initial Commit (Part B):** `5debd62` (`research: implement projective camera simulator and kinematic baselines`)
- **Experiment Config:** `research/real_data/configs/week2_benchmark.json` (`week2_projective_fov_kinematic_baselines_v2_qa`, seed `202602`)
- **Scope:** Strictly Week 2 — synthetic projective broadcast camera-frustum simulator, 4-class missingness taxonomy, causal training-free kinematic baselines (`B0–B3`), oracle-conditioned FOV-complement ablation (`B4_oracle_conditioned_fov_ablation`), match-level evaluation splits, leakage & sampler-safety tests, and visual diagnostics. No neural learning, no Week 3/4 tactical estimators, no identity/re-entry inference.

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
A main-stand gantry camera sits at `C = [L/2, W + 26.0, -36.0]^T` (`16:9` aspect) looking toward `A = [aim_x, aim_y, 0]^T`. With right-handed basis `R = [r; d; f] ∈ SO(3)`, `t = -R C`, and normalized intrinsics `K = diag(fx, fy, 1)` (`fx = 1 / tan(hfov / 2)`, `fy = fx * aspect_ratio`):

```text
H_pitch_to_img = K [R[:, 0], R[:, 1], t]   ∈ R^{3×3}
[u·w, v·w, w]^T = H_pitch_to_img [x, y, 1]^T
H_img_to_pitch = inv(H_pitch_to_img)
```

- Visible points satisfy `w > 0`, `u ∈ [-1, 1]`, `v ∈ [-1, 1]`.
- Mapping viewport corners `(-1, -1), (1, -1), (1, 1), (-1, 1)` through `H_img_to_pitch` yields the unclipped projective trapezoid `unclipped_polygon_pitch`; Sutherland–Hodgman clipping to `[0, L] × [0, W]` yields `visible_polygon_pitch` (used for pitch-area reporting and plotting).
- **Degeneracy guards:** `validate_homography` raises `ValueError` on non-finite entries, `|det| < 1e-12`, or `cond(H) > 1e8`. `visible_ground_polygon` rejects grazing angles where any corner ray intersects above the horizon (`w_fwd <= 0`).
- **Unclipped-viewport visibility test:** Player visibility tests `unclipped_polygon_pitch` so players legitimately outside pitch lines (e.g., goalkeepers inside goal mouth, throw-ins) inside the camera lens remain `visible_and_detected`.

### Synthetic Camera Policies (`research/real_data/visibility/policies.py`)
All 4 policies update causally at **25 Hz** (`alpha = 1 - exp(-dt / tau)`):

| Policy ID | HFOV Range (default) | `tau_pan` / `tau_zoom` | Dead-zone | Aim / Zoom Jitter | J03WMX Median In-FOV | J03WMX Off-Screen % | Mean Pitch Area |
|---|---|---|---|---|---:|---:|---:|
| `tight_follow` | `26°–36°` (`31°`) | `0.35 s / 0.90 s` | `2.0 m` | `0.15 m / 0.10°` | `12.0` | `46.39%` | `1,448.0 m²` |
| `medium_broadcast` (primary) | `36°–48°` (`42°`) | `0.50 s / 1.20 s` | `3.0 m` | `0.20 m / 0.15°` | `16.0` | `30.75%` | `2,285.8 m²` |
| `wide_tactical` | `52°–64°` (`58°`) | `0.60 s / 1.50 s` | `4.0 m` | `0.15 m / 0.10°` | `20.0` | `15.30%` | `3,579.0 m²` |
| `high_lag_broadcast` | `34°–46°` (`40°`) | `1.20 s / 2.20 s` | `5.0 m` | `0.35 m / 0.25°` | `16.0` | `32.07%` | `2,148.3 m²` |
| Legacy rect `45×54 m` (`mask.py` ref) | Non-projective box | `0 s` (no lag) | `0 m` | `0` | `12.0` (P1) | — | `2,430.0 m²` |

---

## 3. Visibility & Missingness Taxonomy (`research/real_data/visibility/visibility_sim.py`)

Every `(frame, athlete)` state is classified into one of four mutually exclusive categories:
1. `visible_and_detected`: valid GT inside `unclipped_polygon_pitch`, detected (`obs_xy = gt_xy`).
2. `in_fov_detector_miss`: valid GT inside `unclipped_polygon_pitch`, dropped by the independent synthetic Markov detector-dropout process (`obs_xy = NaN`; **not** labeled as true visual occlusion).
3. `camera_excluded_offscreen`: valid GT strictly outside `unclipped_polygon_pitch` (`obs_xy = NaN`).
4. `unknown_or_unavailable`: no valid GT at this timestamp (bench/substituted/source gap; `obs_xy = NaN`).

Hidden ground truth is masked to `NaN` in `obs_xy` before entering any predictor and retained strictly on the evaluation side.

---

## 4. Spatial Support Audit, Safe Conditioning & Oracle Interpretation

### 4.1 5 Hz Out-of-Support Audit Across All 10 Matches (`medium_broadcast`)
Auditing all 5 Hz player/goalkeeper evaluation states across the 7 DFL matches (14 periods) and 3 Metrica matches (6 periods):

| Support Policy | Dataset | Total Outside Support | `visible_and_detected` | `in_fov_detector_miss` | `camera_excluded_offscreen` | Max OOB `(L, R, T, B)` (m) |
|---|---|---:|---:|---:|---:|---|
| Previous `±2.0 m` apron | DFL (7 matches) | `9,801` | `7,037` | `406` | `2,358` | `(3.00, 3.00, 4.08, 4.60)` |
| Previous `±2.0 m` apron | Metrica (3 matches) | `1,982` | `1,550` | `81` | `351` | `(3.82, 5.25, 5.30, 3.40)` |
| **Adopted `±5.0 m` apron** | **DFL (7 matches)** | **`0`** | **`0`** | **`0`** | **`0`** | `(3.00, 3.00, 4.08, 4.60)` |
| **Adopted `±5.0 m` apron** | **Metrica (3 matches)** | **`16`** | **`13`** | **`3`** | **`0`** | `(3.82, 5.25, 5.30, 3.40)` |

- **Support policy choice (not tuned to held-out test positions):** Adopted GoalX's pre-existing Week 1 stadium run-off perimeter `Support = [-5, L + 5] × [-5, W + 5]` (`b4_support_margin_m = 5.0`), matching the documented `5.0 m` run-off threshold in `validate_tracking.py` and `docs/DATA_SCHEMA.md`.
- The 16 Metrica records outside `±5.0 m` occur in `Sample_Game_2/P1` (`12`: 9 visible, 3 `in_fov_detector_miss`, 0 off-screen), `Sample_Game_2/P2` (`3`: all visible), and `Sample_Game_3/P2` (`1`: visible). Ground truth is **never** clipped or silently dropped; any target falling outside declared model support is explicitly counted and reported in `out_of_support_targets` and `out_of_support_rate`.

### 4.2 Safe FOV-Complement Conditioning (`condition_gaussian_on_fov_complement`)
- **No unsafe clipping fallback & no mixed grid/random weighting:** The previous clip-to-apron fallback and mixed stochastic+grid fallback have both been eliminated.
- **Two mathematically coherent regimes:**
  1. *Importance-sampling path (`stochastic_feasible_count >= 16`):* Uses exclusively the stochastic candidates drawn from the 3-component defensive mixture (updating exact mixture weights across up to `max_attempts = 4` rounds) filtered strictly to `Support \ V_t_unclipped`, with proposal-corrected weights `w_i ∝ p(x_i) / q_mix(x_i)`.
  2. *Deterministic grid-quadrature fallback (`stochastic_feasible_count < 16`):* Discards all stochastic candidates and evaluates a deterministic uniform-area grid over `Support \ V_t_unclipped` (`1.0 m`, refining once to `0.25 m` if needed) exclusively, assigning exact uniform-area quadrature weights proportional to target density `w_j ∝ p(x_j)`. Stochastic samples and grid points are never mixed.
- **Resolution-accurate abstention:** If no feasible point is found at the configured sampling/grid resolution (`min_grid_step = 0.25 m`), `condition_gaussian_on_fov_complement` raises `FeasibleRegionUnavailableError` stating that no feasible point was resolved at configured resolution (without falsely claiming the mathematical complement is provably empty), and `run_b4_ou_kalman_fov_complement` emits an explicit abstained `PredictionRecord` (`abstained=True`, `distribution_type="abstained_infeasible_complement"`, `abstention_reason="no_feasible_point_at_configured_resolution"`).
- **Benchmark path-usage audit:** Across all `983,493` evaluated B4 conditioning calls over the 10 `medium_broadcast` matches (7 DFL + 3 Metrica, `eval_stride=2`) and all `199,109` calls across the 4 camera policies on `DFL-MAT-J03WMX` (`eval_stride=4`), `importance_sampling` accounted for `100.00%` (`1,182,602`), with `deterministic_grid_fallback = 0` and `abstained_unresolved_complement = 0`. The grid-only fallback and sub-resolution abstention paths are verified directly by deterministic unit tests in `test_week2.py`.

### 4.3 Consistent KDE/HDR Scoring Support & NLL Comparability
- **Target predictive distribution (`B4`):** Truncated 2D Gaussian `p_B4(x) ∝ N(x; mu_B3, Sigma_B3) · 1[x ∈ Support \ V_t_unclipped]`, represented by `M = 256` resampled particles.
- **KDE & HDR normalization domain:** `particle_kde_nll_and_hdr()` constructs its `2.5 m` numerical integration grid over the **exact same support** `Support \ V_t_unclipped` (`[-5, L + 5] × [-5, W + 5] \ V_t_unclipped`), including off-pitch apron cells, and normalizes `sum(p_grid) * cell_area = 1.0`.
- **Out-of-support targets:** If `y ∉ Support`, `particle_kde_nll_and_hdr()` returns `(None, None, None, False)` and increments `out_of_support_targets` rather than assigning an invalid density; MDE, FDE, and Energy Score still include all predicted targets without discarding ground truth.
- **NLL comparability caveat:** `kde_nll_in_support_nats` is a truncated, Silverman-bandwidth KDE approximation on `Support \ V_t_unclipped` and is **NOT directly comparable** on an apples-to-apples basis with the unbounded analytical Gaussian NLL (`gaussian_nll_nats` on `R^2`) from `B1–B3`. **Energy Score (2D CRPS, metres)** is the primary strictly proper cross-family scoring rule across all baselines.

### 4.4 Explicit Oracle Interpretation of `B4_oracle_conditioned_fov_ablation`
- `B4_oracle_conditioned_fov_ablation` receives **privileged oracle inputs**: both the exact synthetic missingness category (`camera_excluded_offscreen` vs. `in_fov_detector_miss`) and the exact simulated camera frustum `V_t`.
- It is an **oracle-conditioned geometric ablation**, **not** a deployable camera-only estimator. Every `B4` `PredictionRecord` sets `uses_oracle_visibility_category = True` (whereas `B0–B3` set `False`).
- `0.00%` sample FOV violation on `B4` is **constraint satisfaction by construction**, not evidence of real-world off-screen detection.
- `B3_ou_kalman` remains the non-oracle OU-Kalman baseline; `B4`'s negative control on `in_fov_detector_miss` confirms in-FOV detector misses are never forced outside `V_t`.

---

## 5. Causal Baselines & Evaluation Protocol

All methods operate causally at **5 Hz** on `obs_xy[:t+1]` only:
- **B0 (`B0_abstain`):** Observation-only abstention (`0%` off-screen coverage, `0%` hallucination risk).
- **B1 (`B1_last_observed`):** Last observed position + isotropic diffusion variance `sigma_obs^2 + 2 D * age`.
- **B2 (`B2_windowed_damped_cv`):** Trailing weighted-OLS velocity (gap-trimmed `> 1.0 s`, clamped `<= 11 m/s` / `6 m/s^2`), exponentially damped `psi(age) = (1 - exp(-gamma * age)) / gamma`.
- **B3 (`B3_ou_kalman`, non-oracle):** Exact continuous-time 2D OU-velocity Kalman filter (`dp = v dt`, `dv = -theta v dt + sigma_a dW_t`, exact decoupled Joseph-form scalar equivalence verified to `1e-11`).
- **B4 (`B4_oracle_conditioned_fov_ablation`, oracle-conditioned):** B3 conditioned on `Support \ V_t_unclipped` for `camera_excluded_offscreen` only (`M = 256` particles).

### Splits & Train-Only Tuning
- **Primary (DFL 7-Match LOMO):** Hyperparameters tuned strictly on 6 training matches per fold minimizing match-mean Energy Score (`B2: W=0.6, gamma=0.35, q=0.6` and `B3: theta=0.35, sigma_a=2.0, sigma_meas=0.25` unanimous across all 7 folds; `B1: D=3.0` in 4 folds, `6.0` in 3 folds).
- **Secondary (Fortuna Düsseldorf Grouped Sensitivity):** 5 Fortuna home matches vs. 2 non-Fortuna matches in both train→test directions. Small-sample sensitivity check only; not population-level statistical evidence.
- **External (Metrica 3-Match Zero-Shot):** DFL consensus parameters evaluated without any Metrica tuning.

---

## 6. Coverage Accounting (Unconditional vs. 10-Second Age Window)

Scoring metrics in Section 7 evaluate predictions within the configured `<= 10.0 s` evidence-age window (`eval_stride = 2`). Because roughly half of all off-screen player frames persist beyond `10 s` (e.g., far-side goalkeepers and weak-side defenders), we report full target eligibility counts and excluded age distributions explicitly alongside conditional window coverage:

| Split & Category | Total Eligible Targets | Within `<=10 s` Window (`%`) | Exceeds `>10 s` Window (`%`) | Cold-Start (`%`) | Infeasible Abstained | Excluded Age (`p50 / p90 / max`, s) | `B1–B4` Cond. Cov (`<=10s`, incl. cold) | `B1–B4` Overall Cov (All Eligible) | `B0` Overall Cov |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| DFL 7-Match `camera_excluded_offscreen` | `704,384` | `336,237` (`47.88%`) | `364,978` (`51.82%`) | `3,169` (`0.45%`) | `0` | `21.4–26.8 / 61.6–102.6 / 172.8–518.6` | `99.07%` (`100.0%` nonzero-hist) | `99.55%` | `0.00%` |
| DFL 7-Match `in_fov_detector_miss` | `73,189` | `72,974` (`99.71%`) | `195` (`0.27%`) | `20` (`0.03%`) | `0` | — | `99.97%` (`100.0%` nonzero-hist) | `99.97%` | `0.00%` |
| Metrica 3-Match `camera_excluded_offscreen` | `284,584` | `143,443` (`50.45%`) | `138,835` (`48.79%`) | `2,306` (`0.81%`) | `0` | `23.0–25.0 / 69.6–81.4 / 241.0–261.0` | `98.43%` (`100.0%` nonzero-hist) | `99.19%` | `0.00%` |

---

## 7. Revised Benchmark Results (`medium_broadcast`, `<= 10.0 s` Window, `±5.0 m` Support)

> **Week 3 evaluation-integrity update:** The tables below reflect the rerun of `week2_benchmark.py` after two Week 3 evaluation corrections (detailed in `docs/WEEK3_EVALUATION_PROTOCOL.md`):
> 1. **Period-scoped composite keys (`(period, frame_id, entity_id)`, `(period, frame_id)`, `(period, entity_id)`):** Prevented cross-half episode interleaving where Period 1 and Period 2 timestamps both reset to `0 s`, reducing `step_speed_gt_12mps_rate` from `11.15%–11.23%` to `0.03%–0.13%` and correcting `FDE` by `~0.01–0.06 m`.
> 2. **Tail-safe particle subsampling (`np.linspace(0, m-1, 64, dtype=int)`):** Replaced `samples[:: m//48][:48]` in `energy_score_from_samples` and `particle_kde_nll_and_hdr`, which had truncated indices `240..255` of systematically resampled B4 clouds (`+0.15 m` artificial Energy Score bias). Fixing this reduced `B4` Energy Score from `3.78 → 3.63 m` (DFL) and `3.49 → 3.33 m` (Metrica), while `B0–B3` MDE, Energy Score, Gaussian NLL, and HDR metrics were unchanged.

### 7.1 Primary: DFL 7-Match Leave-One-Match-Out (`camera_excluded_offscreen`)

| Method | MDE (m) | FDE (m) | Energy Score (m) | Gaussian NLL (nats) | Trunc. KDE NLL† (nats) | 90% HDR Cov / Area | Point / Sample FOV Viol | Out-of-Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_abstain` | — | — | — | — | — | — | — | `0` |
| `B1_last_observed` | `7.20 ± 0.51` | `9.51 ± 0.79` | `5.27 ± 0.36` | `6.18 ± 0.16` | — | `86.2%` / `528 m²` | `19.9%` / `19.6%` | `0` |
| `B2_windowed_damped_cv` | **`4.81 ± 0.36`** | **`7.08 ± 0.58`** | **`3.55 ± 0.24`** | **`5.19 ± 0.19`** | — | `93.3%` / **`363 m²`** | `3.6%` / `12.8%` | `0` |
| `B3_ou_kalman` (non-oracle) | `4.94 ± 0.38` | `7.21 ± 0.60` | `3.84 ± 0.20` | `5.41 ± 0.19` | — | `99.0%` / `842 m²` | `3.6%` / `14.9%` | `0` |
| `B4_oracle_conditioned_fov_ablation`* | `4.84 ± 0.32` | `7.52 ± 0.56` | `3.63 ± 0.19` | — | `5.46 ± 0.07`† | `98.1%` / `607 m²` | **`0.12%`** / **`0.00%`**‡ | `0` |

*\*Oracle-conditioned ablation (`uses_oracle_visibility_category=True` + exact `V_t`). †Truncated Silverman KDE NLL on `Support \ V_t`; not directly comparable to unbounded Gaussian NLL. ‡Constraint satisfaction by construction.*

#### DFL LOMO Horizon-Stratified MDE (m, match mean ± std)

| Horizon | `B1` | `B2` | `B3` | `B4` (Oracle Ablation) |
|---:|---:|---:|---:|---:|
| `0.4 s` | `0.83 ± 0.06` | **`0.21 ± 0.02`** | `0.26 ± 0.03` | `0.31 ± 0.02` |
| `1.0 s` | `2.13 ± 0.15` | **`0.72 ± 0.06`** | `0.81 ± 0.07` | `0.86 ± 0.05` |
| `2.0 s` | `4.15 ± 0.28` | **`1.94 ± 0.15`** | `2.06 ± 0.16` | `2.13 ± 0.14` |
| `3.0 s` | `5.98 ± 0.40` | **`3.32 ± 0.24`** | `3.47 ± 0.25` | `3.54 ± 0.22` |
| `5.0 s` | `9.01 ± 0.58` | **`6.04 ± 0.40`** | `6.20 ± 0.42` | `6.18 ± 0.39` |
| `8.0 s` | `12.15 ± 0.87` | `9.24 ± 0.72` | `9.39 ± 0.74` | **`8.98 ± 0.59`** |

### 7.2 DFL LOMO `in_fov_detector_miss` (Negative Control for FOV-Complement Guard)
`B4_oracle_conditioned_fov_ablation` reproduces `B3_ou_kalman` identically (`MDE 0.51 ± 0.03 m`, `FDE 0.52 ± 0.03 m`, `Gaussian NLL 1.39 ± 0.05 nats`, `90% HDR 99.1% / 20.8 m²`), confirming in-FOV detector misses are never pushed outside `V_t` (`B2: MDE 0.46 ± 0.03 m, NLL 1.54 nats`; `B1: MDE 1.15 ± 0.05 m`).

### 7.3 Secondary: Fortuna Düsseldorf Grouped Sensitivity (Small-Sample Check)

| Split Direction | `B1` MDE / ES | `B2` MDE / ES | `B3` MDE / ES | `B4` (Oracle) MDE / ES (Sample FOV Viol) |
|---|---:|---:|---:|---:|
| Train 2 non-Fortuna → Test 5 Fortuna | `7.43 / 5.43 m` | **`4.94 / 3.65 m`** | `5.09 / 3.92 m` | `4.95 / 3.69 m` (`0.00%`‡) |
| Train 5 Fortuna → Test 2 non-Fortuna | `6.63 / 4.87 m` | **`4.46 / 3.32 m`** | `4.57 / 3.63 m` | `4.58 / 3.46 m` (`0.00%`‡) |

### 7.4 External: Metrica Sports 3-Match Zero-Shot (`camera_excluded_offscreen`, no Metrica tuning)

| Method | MDE (m) | FDE (m) | Energy Score (m) | 8.0 s MDE (m) | Gaussian / Trunc. KDE NLL (nats) | 90% HDR Cov / Area | Sample FOV Viol | Out-of-Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1_last_observed` | `6.50 ± 0.17` | `8.57 ± 0.28` | `4.76 ± 0.12` | `11.03 ± 0.34` | `5.89 ± 0.07` (G) | `84.7%` / `363 m²` | `18.41%` | `0` |
| `B2_windowed_damped_cv` | **`4.18 ± 0.04`** | **`6.20 ± 0.12`** | **`3.16 ± 0.04`** | `8.18 ± 0.09` | **`4.88 ± 0.03`** (G) | `95.3%` / **`354 m²`** | `13.03%` | `0` |
| `B3_ou_kalman` (non-oracle) | `4.30 ± 0.04` | `6.32 ± 0.12` | `3.50 ± 0.04` | `8.32 ± 0.11` | `5.12 ± 0.04` (G) | `99.5%` / `817 m²` | `15.15%` | `0` |
| `B4_oracle_conditioned_fov_ablation`* | `4.32 ± 0.10` | `6.82 ± 0.18` | `3.33 ± 0.05` | **`8.07 ± 0.17`** | `5.34 ± 0.04` (KDE†) | `98.7%` / `579 m²` | **`0.00%`**‡ | `0` |

### 7.5 Camera Policy Sensitivity (`DFL-MAT-J03WMX`)

| Policy | Off-Screen % | `B3` MDE / ES / Sample FOV Viol | `B4` (Oracle) MDE / ES / Sample FOV Viol / OOS |
|---|---:|---:|---:|
| `tight_follow` | `46.39%` | `5.65 / 4.24 m / 10.6%` | `5.58 / 4.07 m / 0.0% / 0` |
| `medium_broadcast` | `30.75%` | `4.89 / 3.77 m / 13.2%` | `4.90 / 3.63 m / 0.0% / 0` |
| `wide_tactical` | `15.30%` | `3.74 / 3.20 m / 17.0%` | `3.98 / 3.08 m / 0.0% / 0` |
| `high_lag_broadcast` | `32.07%` | `4.76 / 3.75 m / 15.3%` | `4.78 / 3.59 m / 0.0% / 0` |

---

## 8. Metric-by-Metric Interpretation & Known Limitations

- **MDE:** `B2_windowed_damped_cv` achieves the lowest overall MDE on both DFL LOMO (`4.81 ± 0.36 m`) and Metrica zero-shot (`4.18 ± 0.04 m`), and leads every short-to-mid horizon (`0.4–5.0 s`). `B4_oracle_conditioned_fov_ablation` improves over its non-oracle `B3` parent on DFL (`4.84 m` vs `4.94 m`) and achieves the lowest `8.0 s` MDE (`8.98 m` DFL / `8.07 m` Metrica), but is **not** universally better than `B2` (nor even `B3` on Metrica `Sample_Game_3` or `wide_tactical`, where short-horizon FOV boundary repulsion increases mean error slightly).
- **FDE (within-window age-window-censored episode-end error, `0.5 s` gap threshold):** `B2` leads on both DFL (`7.08 m`) and Metrica (`6.20 m`); `B4`'s within-window episode-end error (`7.52 m` DFL / `6.82 m` Metrica) is higher than `B3` (`7.21 m` / `6.32 m`) because right before a player re-enters the advancing camera frustum, FOV-complement conditioning pushes the posterior mean away from the approaching viewport edge (visible in `05_episode_b1_b4_comparison.png`). Auditing all `31,295` within-window FDE endpoints against full 5 Hz timelines (`docs/WEEK3_EVALUATION_PROTOCOL.md` §5): DFL (`21,680`) splits into `13,655` (`62.98%`) observed natural re-entry, `7,958` (`36.71%`) age-window-censored at `10.0 s`, and `67` (`0.31%`) period/stint-boundary-censored (`54` period-end + `13` stint-end); Metrica (`9,615`) splits into `6,442` (`67.00%`) observed natural re-entry, `3,156` (`32.82%`) age-window-censored, and `17` (`0.18%`) period/stint-boundary-censored (`12` period-end + `5` stint-end).
- **Energy Score (primary cross-family proper score):** `B2` leads cleanly on both DFL (`3.55 ± 0.24 m`) and Metrica (`3.16 ± 0.04 m`). With the Week 3 tail-safe particle subsampling fix, `B4` improves substantially over its non-oracle `B3` parent on every single match (`3.63 vs 3.84 m`, `-0.21 m` across 7/7 DFL matches; `3.33 vs 3.50 m`, `-0.17 m` across 3/3 Metrica matches) and across all 4 camera policies, though it still trails `B2` (`-0.075 m` DFL; `-0.175 m` Metrica) because `B3`'s Week 2 grid lower bound `sigma_a = 2.0` leaves `B3` over-dispersed.
- **NLL / KDE NLL:** Among unbounded analytical Gaussians, `B2` leads DFL (`5.19 nats`) and Metrica (`4.88 nats`) on off-screen targets, while `B3` leads on short `in_fov_detector_miss` bursts (`1.39 vs 1.54 nats`). `B4`'s truncated `kde_nll_in_support_nats` (`5.46 nats` DFL, `5.34 nats` Metrica; evaluated on a `systematic_stride=5` subset of `67,250 / 336,237` DFL and `28,690 / 143,443` Metrica eligible particle predictions) is strictly normalized on `Support \ V_t` and reported separately without apples-to-apples comparison to `B1–B3`.
- **HDR Calibration & Sharpness:** `B2` produces the sharpest well-calibrated 90% HDR (`93.3%` coverage / `363 m²` DFL; `95.3%` / `354 m²` Metrica). `B4` reduces `B3`'s over-dispersed 90% HDR area by `27.8%` (`842 → 607 m²` DFL; `817 → 579 m²` Metrica) while keeping coverage close to nominal (`98.1%` / `98.7%`).
- **FOV Constraint Satisfaction:** `B4`'s `0.00%` sample FOV violation (vs. `12.8%–19.6%` for `B1–B3`) is constraint satisfaction by construction given oracle visibility + frustum; residual `0.12%–0.14%` point-mean FOV violation reflects non-convex bimodal posterior means falling inside `V_t`.
- **Candid failure case (`06_failure_case_offscreen_turn.png`):** `DFL-OBJ-J01APO` executes a `36.3 m` unobserved transition sprint over `6.4 s`; all kinematic baselines fail by `22–26 m`, quantifying the tactical-context gap targeted in Week 4.
- **Sample-size caution:** 7 DFL matches (5 sharing Fortuna Düsseldorf) and 3 Metrica matches cannot support population-level significance claims.

---

## 9. Exact Reproduction Commands

```powershell
# 1. Run Week 2 unit, causality, geometry, sampler-safety, support, oracle, and coverage tests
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
