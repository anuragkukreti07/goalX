# GoalX Week 3 — Evaluation Protocol, Calibration & Leakage Audit

- **Branch:** `feat/offscreen-research`
- **Starting Baseline Commit:** `74bdc36` (`research: correct B4 grid fallback weighting`)
- **Primary Evaluation Harness:** `research/real_data/evaluation/week2_metrics.py`, `research/real_data/evaluation/week2_benchmark.py`, `research/real_data/evaluation/week3_audit.py`
- **Automated Regression & Leakage Gate:** `research/real_data/evaluation/test_week3_evaluation.py` + `research/real_data/evaluation/test_week2.py`
- **Scope:** Strictly Week 3 — evaluation integrity, period-scoped identity keys, probabilistic calibration methodology, KDE/HDR & Energy Score numerical audits, age-window & robustness sensitivity, automated train/test leakage audit, and match-level paired statistical reporting. No neural models, no Week 4 tactical/team-shape estimators, and no retuning on held-out matches.

---

## 1. Evaluation Units & Period-Scoped Composite Identity Keys

### 1.1 Ten-Match Period/Frame Identity Audit
Inspection of the actual loaded 25 Hz and 5 Hz arrays across all 10 benchmark matches (`7` DFL/IDSSE + `3` Metrica Sports) revealed **zero frame-ID overlap** between Period 1 and Period 2, **but universal period-relative timestamp resets (`0.0 s` at Period 2 start) and 19–22 reused `entity_id`s per match**:

| Dataset | Match ID | P1 Frame Range | P2 Frame Range | Frame Overlap (25 Hz / 5 Hz) | Reused Entities (of Total) | P1 / P2 Timestamp Reset? | Old `by_entity` Cross-Period Interleaving Transitions |
|---|---|---|---:|---:|---:|---|---:|
| `dfl_idsse` | `DFL-MAT-J03WMX` | `10000–80705` | `100000–175255` | `0 / 0` | `22 / 32` | Yes (`0.0–2828.2` / `0.0–3010.2 s`) | `15,940` |
| `dfl_idsse` | `DFL-MAT-J03WN1` | `10000–79285` | `100000–172270` | `0 / 0` | `21 / 29` | Yes (`0.0–2771.4` / `0.0–2890.8 s`) | `14,508` |
| `dfl_idsse` | `DFL-MAT-J03WOH` | `10000–79420` | `100004–167789` | `0 / 0` | `22 / 32` | Yes (`0.0–2776.8` / `0.16–2711.56 s`) | `37,776` |
| `dfl_idsse` | `DFL-MAT-J03WOY` | `10000–79110` | `100001–173421` | `0 / 0` | `21 / 32` | Yes (`0.0–2764.4` / `0.04–2936.84 s`) | `35,637` |
| `dfl_idsse` | `DFL-MAT-J03WPY` | `10000–79130` | `100002–177077` | `0 / 0` | `22 / 31` | Yes (`0.0–2765.2` / `0.08–3083.08 s`) | `31,005` |
| `dfl_idsse` | `DFL-MAT-J03WQQ` | `10000–79200` | `100001–173136` | `0 / 0` | `22 / 31` | Yes (`0.0–2768.0` / `0.04–2925.44 s`) | `28,033` |
| `dfl_idsse` | `DFL-MAT-J03WR9` | `10000–78350` | `100000–178455` | `0 / 0` | `20 / 31` | Yes (`0.0–2734.0` / `0.0–3138.2 s`) | `15,981` |
| `metrica` | `Sample_Game_1` | `1–71266` | `71269–145004` | `0 / 0` | `22 / 28` | Yes (`0.0–2850.6` / `0.0–2949.4 s`) | `17,283` |
| `metrica` | `Sample_Game_2` | `1–67941` | `67942–141152` | `0 / 0` | `22 / 26` | Yes (`0.0–2717.6` / `0.0–2928.4 s`) | `15,259` |
| `metrica` | `Sample_Game_3` | `1–69661` | `69662–143757` | `0 / 0` | `19 / 35` | Yes (`0.0–2786.4` / `0.0–2963.8 s`) | `14,266` |

**Real defect verdict:** Although `(frame_id, entity_id)` had `0` frame-level collisions in these 10 matches, grouping episodes by `entity_id` alone and sorting by period-relative `timestamp_s` interleaved Period 1 and Period 2 off-screen episodes (`14,266–37,776` cross-half transitions per match). This corrupted `step_speed_gt_12mps_rate` (`11.15%–11.23%` instead of true `0.03%–0.13%`) and biased episode-end `fde_m` by `~0.01–0.06 m`.

### 1.2 Frozen Composite-Key Contract
All evaluation lookups, caches, and trajectory aggregations now require explicit period-scoped keys:
- **Ground-truth position lookup:** `(period, frame_id, entity_id) -> np.ndarray(2,)`
- **Camera-state lookup:** `(period, frame_id) -> CameraFrameState`
- **KDE feasible-grid cache:** `(period, frame_id, pitch_margin_m, kde_grid_step_m)`
- **Episode grouping (FDE and step-speed diagnostics):** `(period, entity_id)` sorted by `timestamp_s`
- **Release gate:** `test_two_period_reused_frame_and_entity_keys_never_collide_or_join_episodes` constructs a synthetic two-period match with deliberately identical `frame_id`s, identical `entity_id`, opposite ground-truth positions, and distinct camera polygons across periods, verifying zero cross-period leakage on both Gaussian and B4 KDE scoring paths.

---

## 2. Datasets & Locked Split Structure

The primary benchmark evaluates **10 full-pitch optical-tracking matches** (camera simulated causally at `25 Hz`; estimator evaluated at `5 Hz`, `eval_stride = 2` -> `2.5 Hz` scored grid):

1. **Primary — DFL/IDSSE 7-Match Leave-One-Match-Out (LOMO):**
   - Matches: `DFL-MAT-J03WMX`, `DFL-MAT-J03WN1`, `DFL-MAT-J03WOH`, `DFL-MAT-J03WOY`, `DFL-MAT-J03WPY`, `DFL-MAT-J03WQQ`, `DFL-MAT-J03WR9`.
   - For each fold, 1 full match is held out; baselines are tuned strictly on the remaining 6 matches.
2. **Secondary — Fortuna Düsseldorf Grouped Sensitivity Check:**
   - Because 5 of the 7 DFL matches share Fortuna Düsseldorf as home team (`J03WMX`, `J03WOH`, `J03WOY`, `J03WPY`, `J03WR9`) while 2 do not (`J03WN1`, `J03WQQ`), both grouped directions are evaluated (`Train 2 non-Fortuna -> Test 5 Fortuna` and `Train 5 Fortuna -> Test 2 non-Fortuna`). Small-sample sensitivity check only.
3. **External — Metrica Sports 3-Match Zero-Shot:**
   - Matches: `Sample_Game_1`, `Sample_Game_2`, `Sample_Game_3`.
   - Evaluated strictly zero-shot using DFL LOMO consensus parameters; Metrica never enters tuning or model selection.

**Locked Primary Experimental Unit:** The **match** (`N = 7` DFL, `N = 3` Metrica). Primary summary statistics are match-macro means and standard deviations across matches; pooled frame counts are reported solely as supplementary denominator accounting.

---

## 3. Train-Only Tuning Rules & Leakage Audit

### 3.1 Proven Invariants
Through static call-graph inspection (`run_split_protocol` in `research/real_data/evaluation/week2_benchmark.py`) and automated spy instrumentation (`test_split_protocol_train_test_leakage_spy_and_cache_identity`):
- **LOMO isolation:** Across all 7 DFL LOMO folds, the held-out `test_match_id` never appears in `train_matches` (`set(train_mids) == set(dfl_ids) - {test_mid}`).
- **Zero-shot Metrica isolation:** Exactly `9` tuning invocations occur (`7` LOMO + `2` Fortuna grouped); `0` Metrica matches ever enter `_tune_on_train_matches`.
- **Fortuna grouped isolation:** `train_mids` and `test_mids` are strictly disjoint in both grouped directions.
- **Locked tuning objective:** Match-macro mean `energy_score_m` on `camera_excluded_offscreen` at `<= 10.0 s` (`tune_stride = 5`), computed strictly on training matches.
- **No frame-level random split & no global fitted preprocessing:** All coordinate transforms are deterministic analytic metadata mappings; no mean/variance/PCA scaler is fitted across matches.
- **Hardened tuning cache identity:** `score_cache` keys include `(dataset, match_id, policy_id, seed, dropout_cfg, max_age, tune_stride, method, cand)` so cached scores can never collide across matches, camera policies, seeds, dropout configs, or age cutoffs (verified by unit test).
- **Causal camera & hidden-GT separation:** Verified in `test_week2.py` (`test_camera_causality_*`, `test_baselines_causality_and_no_hidden_gt_leakage_*`, `test_invariant3_no_future_event_inputs_*`).

---

## 4. Primary vs. Sensitivity Age Windows

Because approximately half of all `camera_excluded_offscreen` frames occur at evidence ages `> 10.0 s` (e.g., far-side goalkeepers and weak-side defenders with excluded median age `21.4–26.8 s`, max `172.8–518.6 s`), we keep **`<= 10.0 s`** as the **locked primary Week 2/3 window** and audit sensitivity at **`5.0 s`, `10.0 s`, `15.0 s`, and `20.0 s`** using the **exact same locked Week 2 parameters (no retuning)**.

### 4.1 DFL 7-Match LOMO Age-Window Sensitivity (`camera_excluded_offscreen`, match-macro means)

| Age Cutoff | Retained Targets (`%` of `704,384`) | `B1–B4` Overall Cov (All Eligible) | `B1` MDE / ES (m) | `B2` MDE / ES (m) | `B3` MDE / ES (m) | `B4` (Oracle*) MDE / ES (m) | `B2` vs `B4` 90% HDR Cov / Area |
|---:|---:|---:|---:|---:|---:|---:|---|
| `<= 5.0 s` | `210,532` (`30.00%`) | `99.55%` | `4.65 / 3.44` | **`2.56 / 1.98`** | `2.68 / 2.13` | `2.74 / 2.07` | `B2: 96.5% / 151 m²` vs `B4: 98.9% / 238 m²` |
| **`<= 10.0 s` (Primary)** | **`336,237` (`47.88%`)** | **`99.55%`** | `7.20 / 5.27` | **`4.81 / 3.55`** | `4.94 / 3.84` | `4.84 / 3.63` | `B2: 93.3% / 363 m²` vs `B4: 98.1% / 607 m²` |
| `<= 15.0 s` | `420,732` (`59.89%`) | `99.55%` | `8.77 / 6.40` | `6.31 / 4.63` | `6.45 / 5.02` | **`6.13 / 4.62`** | `B2: 92.7% / 616 m²` vs `B4: 98.0% / 933 m²` |
| `<= 20.0 s` | `480,564` (`68.39%`) | `99.55%` | `9.80 / 7.15` | `7.35 / 5.38` | `7.48 / 5.85` | **`6.95 / 5.27`** | `B2: 93.0% / 904 m²` vs `B4: 97.9% / 1,182 m²` |

### 4.2 Metrica 3-Match Zero-Shot Age-Window Sensitivity (`camera_excluded_offscreen`, match-macro means)

| Age Cutoff | Retained Targets (`%` of `284,584`) | `B1–B4` Overall Cov (All Eligible) | `B1` MDE / ES (m) | `B2` MDE / ES (m) | `B3` MDE / ES (m) | `B4` (Oracle*) MDE / ES (m) | `B2` vs `B4` 90% HDR Cov / Area |
|---:|---:|---:|---:|---:|---:|---:|---|
| `<= 5.0 s` | `91,571` (`32.21%`) | `99.19%` | `4.25 / 3.12` | **`2.24 / 1.79`** | `2.36 / 1.96` | `2.48 / 1.91` | `B2: 97.6% / 149 m²` vs `B4: 99.3% / 231 m²` |
| **`<= 10.0 s` (Primary)** | **`143,443` (`50.45%`)** | **`99.19%`** | `6.50 / 4.76` | **`4.18 / 3.16`** | `4.30 / 3.50` | `4.32 / 3.33` | `B2: 95.3% / 354 m²` vs `B4: 98.7% / 579 m²` |
| `<= 15.0 s` | `176,452` (`62.05%`) | `99.19%` | `7.80 / 5.72` | `5.40 /` **`4.05`** | `5.54 / 4.53` | **`5.36`** `/ 4.19` | `B2: 95.1% / 591 m²` vs `B4: 98.6% / 877 m²` |
| `<= 20.0 s` | `199,792` (`70.24%`) | `99.19%` | `8.65 / 6.34` | `6.24 /` **`4.69`** | `6.37 / 5.27` | **`6.06`** `/ 4.77` | `B2: 95.3% / 864 m²` vs `B4: 98.6% / 1,104 m²` |

**Target-population shift interpretation:** Widening the cutoff from `5 s` to `20 s` increases retained off-screen targets from `30% -> 68%` (DFL) and `32% -> 70%` (Metrica), systematically adding longer-horizon episodes where unconstrained Gaussians spill heavily into the visible frustum `V_t`. Consequently, `B2` leads clearly at `5–10 s`, while oracle FOV-complement exclusion (`B4`) gains relative advantage at `15–20 s`. Cutoffs are **not** used to cherry-pick headlines; `10.0 s` remains the locked primary benchmark window.

---

## 5. Metrics, Mathematical Definitions & Exact Denominator Reconciliation

For each match and missingness category (`camera_excluded_offscreen`, `in_fov_detector_miss`), `validate_metric_denominators()` enforces exact reconciliation across all coverage partitions and determinable metric denominators on every report (failing with `ValueError` on any mismatch; verified across all `100` stored per-match category reports in `week2_benchmark_results.json`):

1. Coverage partitions: `total_eligible_targets == within_age_window_targets + exceeds_age_window_targets + cold_start_targets`; `within_age_window_targets == predicted_targets_within_age_window + explicitly_abstained_within_age_window`; `total_eligible_targets == predicted_targets_all_eligible + explicitly_abstained_all_eligible`; `infeasible_abstained_targets <= explicitly_abstained_within_age_window`; `infeasible_abstained_targets_all <= explicitly_abstained_all_eligible`.
2. Core point/proper-score & rate denominators: `metric_denominators["mde_m"] == metric_denominators["energy_score_m"] == metric_denominators["outside_pitch_rate"] == metric_denominators["out_of_support_rate"] == predicted_targets_within_age_window`, with exact bounds on `outside_pitch_targets` / `out_of_support_targets` (`0 <= count <= pred_win`) and null/zero consistency.
3. Episode & step-speed denominators: `0 <= fde_m <= pred_win`; all five `fde_endpoint_classification` counts (`age_window_censored`, `period_or_data_boundary_censored`, `gap_terminated_0p5s_rule`, `observed_natural_termination`, `unknown_or_data_censored`) are non-negative and sum **exactly** to `metric_denominators["fde_m"]`; `step_speed_gt_12mps_rate` preserves the exact recorded transition count and is checked against the necessary upper-bound sanity limit `0 <= step_speed_denom <= pred_win - fde_m` (not an exact reconstruction, since valid transitions also require `0 < dt <= 0.5 s` and non-null adjacent means) plus zero-vs-null consistency.
4. Density & HDR denominators: `gaussian_nll_nats + eligible_particle_predictions == pred_win`; `kde_nll_in_support_nats == kde_subsampling["scored_by_kde_hdr"] <= eligible_particle_predictions`; `hdr_coverage` denominator equals `gaussian_nll_nats + kde_nll_in_support_nats` whenever HDRs are computed (and `0` iff `hdr_coverage["90"] is None`).
5. FOV denominators: `point_fov_violation_rate` and `sample_fov_violation_rate` denominators equal `pred_win` when non-zero, are restricted strictly to `camera_excluded_offscreen`, and match zero-vs-null consistency.
6. Stratified denominators: every `by_horizon` and `calibration_by_age_band` entry enforces `0 <= hdr_count <= count <= pred_win`, `hdr_count <= hdr_coverage_denom`, `mde_es_count == count`, `hdr_kde_count == hdr_count`, and disjoint age-band sums `sum(count) <= pred_win` and `sum(hdr_count) <= hdr_coverage_denom`.

### Metric Definitions
- **MDE (m):** Mean Euclidean error `||mu_t - y_t||_2` over all `predicted_targets_within_age_window`.
- **Within-Window (Age-Window-Censored) Episode-End Error (`fde_m`, m):** Mean Euclidean error at the final within-window scored frame of each contiguous off-screen episode grouped strictly by `(period, entity_id)` using **`EPISODE_GAP_THRESHOLD_S = 0.5 s`** (at 5 Hz with `eval_stride = 2`, consecutive scored timestamps are `0.40 s` apart, so `dt > 0.5 s` splits on any missing scored sample `>= 0.80 s`).
  - **Endpoint-censoring classification (`fde_episode_semantics = "within_age_window_censored_episode_end"`):** Because `fde_m` evaluates within-window records (`evidence_age_s <= max_age_s`), endpoints are classified strictly from subsequent evidence rather than ever inferring natural termination from the absence of a later record (defaulting to `unknown_or_data_censored` when no full entity timeline or subsequent transition evidence is supplied). Auditing all `31,295` within-window FDE endpoints across all 10 matches against the full 5 Hz period timelines (`<= 10.0 s`, `medium_broadcast`, `eval_stride = 2`):
    - **DFL (`7` matches, `21,680` FDE endpoints):** `13,655` (`62.98%`) `observed_natural_termination` (confirmed FOV re-entry / category transition within `<= 0.5 s`), `7,958` (`36.71%`, range `34.0%–39.0%`) `age_window_censored`, `67` (`0.31%`) `period_or_data_boundary_censored` (`54` at period end + `13` at entity ground-truth stint end / substitution, `0` unavailable-GT-next), `0` `gap_terminated_0p5s_rule`, `0` `unknown_or_data_censored`.
    - **Metrica (`3` matches, `9,615` FDE endpoints):** `6,442` (`67.00%`) `observed_natural_termination`, `3,156` (`32.82%`, range `30.6%–35.7%`) `age_window_censored`, `17` (`0.18%`) `period_or_data_boundary_censored` (`12` at period end + `5` at entity stint end, `0` unavailable-GT-next), `0` `gap_terminated_0p5s_rule`, `0` `unknown_or_data_censored`.
  - This metric is therefore **not** an unqualified full-episode FDE; per-match reports expose all five counts in `fde_endpoint_classification` summing identically to `metric_denominators["fde_m"]`.
- **Energy Score / 2D CRPS (m) — Primary Cross-Family Proper Score:**
  $$\mathrm{ES}(P, y) = \mathbb{E}_{X \sim P}\|X - y\|_2 - \frac{1}{2}\mathbb{E}_{X, X' \sim P}\|X - X'\|_2$$
  - For Gaussian baselines (`B1–B3`), evaluated with `M = 32` i.i.d. Monte Carlo samples.
  - For particle clouds (`B4`, `m = 256` particles), Term 1 ($\frac{1}{m}\sum_{i=1}^m \|x_i - y\|_2$) is evaluated using the **full** particle array, while Term 2 ($\frac{1}{k(k-1)}\sum_{a \ne b}\|x_{i_a} - x_{i_b}\|_2$) uses a **deterministic evenly spaced subset** (`pairwise_cap = 64`, `np.linspace(0, m - 1, 64, dtype=int)`). This capped calculation is a **deterministic finite-sample approximation** to the full empirical-particle Energy Score (not an unbiased estimator), empirically verified against exact `cap = 256` on `DFL-MAT-J03WMX` Period 1 (`3.6701 m` vs. `3.6822 m`, `-0.012 m`).
- **Gaussian NLL (nats, `B1–B3` only):** Exact analytical 2D multivariate normal negative log density on $\mathbb{R}^2$.
- **Truncated KDE NLL (nats, `B4` only):** Silverman-bandwidth isotropic 2D KDE normalized numerically over `Support \ V_t_unclipped` (`Support = [-5, L+5] × [-5, W+5]`, uniform `grid_step = 2.5 m`; see Section 7.3 for boundary-cell tiling audit). **Not comparable to unbounded Gaussian NLL.**
- **Kinematic Plausibility (`step_speed_gt_12mps_rate`):** Fraction of consecutive adjacent scored steps (**`0 < dt <= STEP_SPEED_MAX_DT_S = 0.5 s`**) within the same `(period, entity_id)` episode whose predicted mean speed exceeds `12.0 m/s`. With period-scoped grouping, `B1–B3` are `0.03%–0.05%` and `B4` is `0.12%–0.13%`.

---

## 6. Probabilistic Calibration Methodology

For nominal levels $\alpha \in \{0.50, 0.80, 0.90, 0.95\}$, we report:
- **Empirical coverage:** $\hat{c}_\alpha = \frac{1}{N}\sum_{i=1}^N \mathbf{1}[y_i \in \mathrm{HDR}_\alpha(P_i)]$
- **Signed coverage error:** $\hat{c}_\alpha - \alpha$ (positive = conservative / over-covered; negative = overconfident / under-covered)
- **Absolute coverage error:** $|\hat{c}_\alpha - \alpha|$
- **Sharpness (area, m²):** Mean area of $\mathrm{HDR}_\alpha(P_i)$.

**Distinct HDR constructions (preserved explicitly via `hdr_construction`):**
- `B1–B3` (`analytical_gaussian_ellipse`): Exact $\chi^2_2(\alpha)$ Mahalanobis ellipse on $\mathbb{R}^2$ with area $\pi \chi^2_2(\alpha)\sqrt{\det \Sigma}$.
- `B4` (`numerical_truncated_kde_grid`): Grid-sorted highest-density cells on `Support \ V_t_unclipped` reaching cumulative mass $\alpha$ (`2.5 × 2.5 m` cells).

### 6.1 Primary DFL 7-Match LOMO Calibration (`camera_excluded_offscreen`, `<= 10.0 s`, match-macro means)

| Method (`hdr_construction`) | 50% Cov (`Signed Err`) / Area | 80% Cov (`Signed Err`) / Area | 90% Cov (`Signed Err`) / Area | 95% Cov (`Signed Err`) / Area |
|---|---:|---:|---:|---:|
| `B1_last_observed` (Gaussian) | `58.1%` (`+8.1 pp`) / `159 m²` | `79.0%` (`-1.0 pp`) / `369 m²` | `86.2%` (`-3.8 pp`) / `528 m²` | `90.5%` (`-4.5 pp`) / `687 m²` |
| `B2_windowed_damped_cv` (Gaussian) | `71.7%` (`+21.7 pp`) / `109 m²` | `88.3%` (`+8.3 pp`) / `254 m²` | `93.3%` (`+3.3 pp`) / **`363 m²`** | `96.0%` (`+1.0 pp`) / **`473 m²`** |
| `B3_ou_kalman` (Gaussian) | `84.9%` (`+34.9 pp`) / `253 m²` | `97.1%` (`+17.1 pp`) / `588 m²` | `99.0%` (`+9.0 pp`) / `842 m²` | `99.6%` (`+4.6 pp`) / `1,095 m²` |
| `B4_oracle_conditioned_fov_ablation`* (Trunc. KDE) | `80.9%` (`+30.9 pp`) / `203 m²` | `95.6%` (`+15.6 pp`) / `446 m²` | `98.1%` (`+8.1 pp`) / `607 m²` | `99.0%` (`+4.0 pp`) / `745 m²` |

### 6.2 Calibration Stratified by Evidence-Age Band (DFL LOMO `camera_excluded_offscreen`, 90% HDR)
Band boundaries `(0,1]s`, `(1,3]s`, `(3,5]s`, `(5,10]s` partition immediate exit inertia, short tactical runs, medium transition intervals, and long off-screen drift. All rates and areas below are **match-macro means (`N = 7` matches)**; `MDE/ES Count` equals full analytical HDR count for `B1–B3`, whereas `B4` HDR/KDE counts reflect `systematic_stride = 5` subsampling (`20.0%`, verified in Section 7.2):

| Evidence-Age Band | Matches | MDE/ES & `B1–B3` HDR Count | `B4` HDR/KDE Count (Stride 5) | `B1` 90% Cov (`Err`) / Area | `B2` 90% Cov (`Err`) / Area | `B3` 90% Cov (`Err`) / Area | `B4`* 90% Cov (`Err`) / Area |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(0, 1] s` | `7` | `51,616` | `10,360` | `99.7%` (`+9.7 pp`) / `73 m²` | `99.5%` (`+9.5 pp`) / `15 m²` | `99.8%` (`+9.8 pp`) / `12 m²` | `99.9%` (`+9.9 pp`) / `49 m²` |
| `(1, 3] s` | `7` | `87,923` | `17,596` | `92.9%` (`+2.9 pp`) / `257 m²` | `97.9%` (`+7.9 pp`) / `111 m²` | `99.3%` (`+9.3 pp`) / `152 m²` | `99.3%` (`+9.3 pp`) / `160 m²` |
| `(3, 5] s` | `7` | `70,993` | `14,192` | `82.8%` (`-7.2 pp`) / `505 m²` | `92.7%` (`+2.7 pp`) / `299 m²` | `98.6%` (`+8.6 pp`) / `591 m²` | `97.5%` (`+7.5 pp`) / `471 m²` |
| `(5, 10] s` | `7` | `125,705` | `25,102` | `78.0%` (`-12.0 pp`) / `920 m²` | `88.0%` (`-2.1 pp`) / `719 m²` | `98.6%` (`+8.6 pp`) / `1,806 m²` | `96.7%` (`+6.7 pp`) / `1,228 m²` |
| **Sum (`<= 10 s`)** | **`7`** | **`336,237`** | **`67,250`** | — | — | — | — |

### 6.3 Stratified Denominators Across Horizons & Metrica Age Bands (`camera_excluded_offscreen`, `<= 10.0 s`)
Every aggregate in `aggregate_match_metrics()` reports both `mde_es_count` (full eligible predictions; also `B1–B3` analytical HDR count) and `hdr_kde_count` (`B4` `systematic_stride = 5` KDE/HDR count):

| Stratum (`<= 10.0 s`) | DFL (`7` Matches) MDE/ES Count | DFL `B4` HDR/KDE Count (Stride 5) | Metrica (`3` Matches) MDE/ES Count | Metrica `B4` HDR/KDE Count (Stride 5) |
|---|---:|---:|---:|---:|
| Horizon `0.4 s` | `22,632` | `4,562` | `10,159` | `2,030` |
| Horizon `1.0 s` | `18,182` | `3,712` | `8,046` | `1,591` |
| Horizon `2.0 s` | `16,433` | `3,303` | `7,201` | `1,430` |
| Horizon `3.0 s` | `14,868` | `3,057` | `6,436` | `1,260` |
| Horizon `5.0 s` | `11,907` | `2,458` | `5,056` | `970` |
| Horizon `8.0 s` | `8,833` | `1,783` | `3,684` | `763` |
| Metrica Age Band `(0, 1] s` | — | — | `22,926` | `4,558` |
| Metrica Age Band `(1, 3] s` | — | — | `38,521` | `7,708` |
| Metrica Age Band `(3, 5] s` | — | — | `30,124` | `6,048` |
| Metrica Age Band `(5, 10] s` | — | — | `51,872` | `10,376` |
| **Metrica Age-Band Sum** | — | — | **`143,443`** | **`28,690`** |

On **`in_fov_detector_miss`** (`72,974` DFL targets within `<= 10 s`, mostly `< 1 s` bursts), all methods are conservative (`B2: 99.0% / 19.3 m²`; `B3 = B4: 99.1% / 20.8 m²`). On **Metrica zero-shot** (`camera_excluded_offscreen`, `<= 10 s`), the same ordering holds (`B1: 84.7% / 363 m²`; `B2: 95.3% / 354 m²`; `B3: 99.5% / 817 m²`; `B4*: 98.7% / 579 m²`).

---

## 7. KDE/HDR Subsampling, Energy Score & Robustness Audits (`DFL-MAT-J03WMX` Period 1)

### 7.1 Major Bug Caught by Phase 2C: Particle Tail-Truncation Defect
During the Phase 2C Energy Score sensitivity audit, comparing `pairwise_cap = 48` against `128` and `256` exposed a **`+0.146 m` systematic bias** in the original `samples[:: max(1, m // 48)][:48]` slice (`3.8218 m` at `cap=48` vs. `3.6822 m` at exact `cap=256`).
- **Root cause:** `condition_gaussian_on_fov_complement` stacks defensive-mixture proposals `[s1, s2, s3]` in order and preserves that ordering via systematic resampling (`0..255`). Slicing `samples[::5][:48]` stopped at index `235`, silently dropping indices `240..255` (the wider `s2/s3` tail), underestimating $\mathbb{E}\|X - X'\|$ and artificially inflating B4 Energy Score.
- **Fix:** Replaced both `energy_score_from_samples` and `particle_kde_nll_and_hdr` with evenly spaced indices spanning `[0, m - 1]` inclusive (`np.linspace(0, m - 1, k, dtype=int)`, default `k = 64`), locked by regression test `test_particle_energy_score_and_kde_do_not_truncate_ordered_tail`.

### 7.2 Post-Fix Numerical Sensitivity Results (`DFL-MAT-J03WMX` Period 1, `25,069` eligible off-screen B4 predictions)

| Audit Axis | Setting | Measured Value(s) | Verdict |
|---|---|---|---|
| **Energy Score — Gaussian MC (`B2` / `B3`)** | `M = 32` vs `128` vs `512` (seed `999`) | `B2: 3.5397 / 3.5404 / 3.5390 m`; `B3: 3.7864 / 3.7863 / 3.7845 m` | `M = 32` accurate to `<= 0.002 m` (seed spread `±0.006 m`); adequate. |
| **Energy Score — Particle Cap (`B4`, fixed)** | `cap = 48` vs `64` (default) vs `128` vs `256` | `3.6650 / 3.6701 / 3.6865 / 3.6822 m` | `cap = 64` within `0.012 m` of exact `256`; tail bias eliminated. |
| **B4 Conditioning Seed Stability** | Seeds `203102`, `203202`, `203302` | `MDE: 5.0000–5.0012 m`; `ES: 3.6684–3.6701 m` | Variance `< 0.002 m`; highly stable. |
| **KDE/HDR Subsampling Bias** | `full` (`25,069/25,069`, stride `1`) vs `systematic_stride=5` (`5,014/25,069`) vs `seeded_random` (`3` seeds) | Full: `5.4566 nats`, `90% HDR 98.33% / 606.6 m²`; Stride-5: `5.4848 nats`, `98.22% / 613.8 m²`; Random seeds: `5.4509–5.4749 nats`, `98.09–98.72% / 599.0–616.0 m²` | Systematic stride-5 agrees with full evaluation within `+0.028 nats`, `-0.11 pp`, `+1.2%` area; all denominators explicitly logged (`DFL: 67,250 / 336,237`; `Metrica: 28,690 / 143,443`). |
| **Support Margin Sensitivity (`B4`)** | `±2.0 m` vs `±5.0 m` (primary) vs `±8.0 m` | `2 m`: `2` OOS, `MDE 4.94 / ES 3.62`, `HDR90 585.9 m²`; `5 m`: `0` OOS, `5.00 / 3.67`, `613.8 m²`; `8 m`: `0` OOS, `5.06 / 3.71`, `646.0 m²` | Smooth monotonic expansion; `±5.0 m` retains `0` off-screen OOS across all 10 matches. |
| **KDE Grid Resolution (`B4`, stride 5)** | `1.5 m` vs `2.5 m` (primary) vs `4.0 m` | `1.5 m: 5.3508 nats / 604.5 m²`; `2.5 m: 5.4848 nats / 613.8 m²`; `4.0 m: 5.6709 nats / 646.2 m²` | Sensitive to grid step because Silverman bandwidth enforces `h >= 0.75 * grid_step_m`; grid step must stay fixed (`2.5 m`) across comparisons. |
| **Camera/Dropout Seed Sensitivity** | `3` seeds (`202602`, `202612`, `202622`) | Off-screen `33.00–33.02%`; `B2 ES 3.536–3.556`; `B3 ES 3.786–3.793`; `B4 ES 3.668–3.673` | Variance `<= 0.02 m`; stable. |

### 7.3 KDE Grid Boundary-Integration Audit (`115.0 × 78.0 m` Support vs. `2.5 m` Grid Step)
All 10 benchmark matches (`7` DFL + `3` Metrica) have pitch dimensions `105.0 × 68.0 m`, giving declared support `[-5, 110] × [-5, 73]` (`115.0 × 78.0 m = 8,970.0 m²`). Under the locked uniform `grid_step_m = 2.5 m` cell-center grid (`_get_support_grid`):
- **X-axis:** `115.0 / 2.5 = 46` exact uniform cells covering `[-5.0, 110.0]` (`x`-centers `-3.75 .. 108.75`).
- **Y-axis:** `78.0 / 2.5 = 31.2`, placing `31` uniform cells covering `[-5.0, 72.5]` (`y`-centers `-3.75 .. 71.25`), omitting the final `0.5 m` lower-apron strip `y ∈ [72.5, 73.0]` (`57.5 m² = 0.64%` of declared support area; integrated grid area `1,426 × 6.25 = 8,912.5 m²`).
- **Consistency & quantified impact:** Both KDE normalization (`sum(p_grid) * cell_area = 1.0`) and HDR area integrate over the exact same uniform cell grid. Direct empirical comparison against exact clipped boundary-cell tiling (`46 × 32 = 1,472` cells, exact `8,970.0 m²` with `0.5 m`-tall 32nd row) on `DFL-MAT-J03WMX` Period 1 (`N = 5,014` stride-5 B4 predictions):
  - `dNLL = +0.00161 nats` (`5.48530 -> 5.48692`, `+0.029%`)
  - `dCov_90 = +0.00040` (`0.98245 -> 0.98285`, `+0.04 pp`)
  - `dArea_90 = +2.31 m²` (`612.97 -> 615.27 m²`, `+0.38%`)
- Because this boundary remainder is `< 0.002 nats` / `< 0.05 pp` / `< 0.4%` area and confined to the outer `4.5–5.0 m` apron strip, the locked `2.5 m` uniform grid is retained as documented approximation without altering primary Week 2 benchmark outputs.

---

## 8. Match-Level Paired Comparisons & Exploratory Uncertainty (`<= 10.0 s`)

Negative difference (`A - B < 0`) favors `method_a` on all lower-is-better metrics. Match-level bootstrap 95% intervals (`2,000` match resamples) are **strictly exploratory** (`N = 7` DFL with 5 Fortuna-sharing matches; `N = 3` Metrica) and **do not establish population-level statistical significance**.

### 8.1 DFL 7-Match LOMO Paired Summary (`camera_excluded_offscreen`)

| Comparison (`A - B`) | Metric | Mean Diff ± Std | Median `[Min, Max]` | Wins (`A / B`) | Exploratory Match Bootstrap 95% Interval |
|---|---|---:|---:|---:|---:|
| **`B2 - B3`** (deployable vs deployable) | `MDE (m)` | `-0.135 ± 0.020` | `-0.138 [-0.173, -0.110]` | `7 / 0` | `[-0.150, -0.122]` |
| **`B2 - B3`** | `Energy Score (m)` | `-0.286 ± 0.036` | `-0.278 [-0.354, -0.230]` | `7 / 0` | `[-0.314, -0.261]` |
| **`B2 - B3`** | `FDE (m)` | `-0.127 ± 0.021` | `-0.125 [-0.170, -0.095]` | `7 / 0` | `[-0.144, -0.113]` |
| **`B2 - B3`** | `90% HDR Area (m²)` | `-478.4 ± 7.1` | `-476.8 [-487.8, -467.0]` | `7 / 0` | `[-483.7, -473.2]` |
| **`B2 - B4_oracle`** (deployable vs oracle*) | `MDE (m)` | `-0.037 ± 0.068` | `-0.049 [-0.130, +0.040]` | `4 / 3` | `[-0.087, +0.012]` |
| **`B2 - B4_oracle`** | `Energy Score (m)` | `-0.075 ± 0.050` | `-0.069 [-0.166, -0.006]` | `7 / 0` | `[-0.113, -0.040]` |
| **`B2 - B4_oracle`** | `8.0 s MDE (m)` | `+0.255 ± 0.172` | `+0.229 [-0.019, +0.488]` | `1 / 6` | `[+0.126, +0.378]` |
| **`B3 - B4_oracle`** (ablation effect of `V_t`) | `MDE (m)` | `+0.099 ± 0.084` | `+0.090 [-0.019, +0.213]` | `2 / 5` | `[+0.036, +0.160]` |
| **`B3 - B4_oracle`** | `Energy Score (m)` | `+0.212 ± 0.035` | `+0.204 [+0.151, +0.260]` | `0 / 7` | `[+0.186, +0.236]` |

**Per-match DFL Energy Score (`B2` / `B3` / `B4*`, m):** `J03WMX`: `3.512 / 3.784 / 3.633`; `J03WN1`: `3.129 / 3.483 / 3.295`; `J03WOH`: `4.008 / 4.238 / 4.015`; `J03WOY`: `3.548 / 3.842 / 3.588`; `J03WPY`: `3.559 / 3.837 / 3.634`; `J03WQQ`: `3.573 / 3.842 / 3.642`; `J03WR9`: `3.547 / 3.852 / 3.592`.

### 8.2 Metrica 3-Match Zero-Shot Paired Summary (`camera_excluded_offscreen`)
- **`B2 - B3`:** `MDE -0.127 m` (`3/3`), `ES -0.342 m` (`3/3`), `FDE -0.120 m` (`3/3`), `90% HDR area -463.4 m²` (`3/3`).
- **`B2 - B4_oracle`:** `MDE -0.143 m` (`3/3`), `ES -0.175 m` (`3/3`), `FDE -0.626 m` (`3/3`), `8.0 s MDE +0.109 m` (`1/2`, `Sample_Game_1/2` favor B4, `Sample_Game_3` favors B2).
- **`B3 - B4_oracle`:** `ES +0.167 m` (`0/3` — B4 improves over B3 on all 3 matches: `3.559->3.369`, `3.463->3.263`, `3.482->3.371`), `MDE -0.016 m` (`1/2` — B4 beats B3 on Games 1–2, loses on Game 3), `FDE -0.506 m` (`3/3` — B3 beats B4 at re-entry edge).

---

## 9. Known Limitations & Non-Comparable Metrics

1. **Small-sample & team-overlap limits:** `7` DFL matches (`5` sharing Fortuna Düsseldorf) and `3` Metrica matches preclude population-level significance testing; all match bootstrap intervals are exploratory.
2. **Oracle vs. deployable boundary:** `B4_oracle_conditioned_fov_ablation` receives exact synthetic missingness labels and exact `V_t`; it must never be reported as a deployable camera-only estimator.
3. **Non-comparable NLLs:** `B4`'s truncated KDE NLL on `Support \ V_t` (`2.5 m` grid, bandwidth floor `1.875 m`) cannot be compared directly to `B1–B3` unbounded Gaussian NLL on $\mathbb{R}^2$. Use **Energy Score** for cross-family comparisons.
4. **Synthetic camera & dropout:** Neither camera trajectories nor Markov detector misses are physically calibrated to paired stadium broadcast video.
5. **Known identities assumed:** Evaluation assumes ground-truth track IDs; identity association and re-entry uncertainty are deferred to Week 5.
6. **B3 Week 2 tuning grid boundary:** `B3`'s Week 2 grid lower bound `sigma_a = 2.0` left `B3` over-dispersed (`99.0%` 90% HDR); kept locked here per Week 3 no-retuning discipline and noted for Week 4 comparisons.

---

## 10. Exact Reproduction Commands

```powershell
# 1. Focused Week 2 + Week 3 evaluation integrity, calibration, denominator, and leakage tests
.\.venv312\Scripts\python.exe -m pytest -v research/real_data/evaluation/test_week2.py research/real_data/evaluation/test_week3_evaluation.py

# 2. Full Week 2 benchmark (with Week 3 period-scoped keys + tail-safe particle scoring)
.\.venv312\Scripts\python.exe research/real_data/evaluation/week2_benchmark.py `
  --config research/real_data/configs/week2_benchmark.json `
  --normalized-root data/external/normalized `
  --out-dir data/external/normalized/week2_outputs

# 3. Full Week 3 audit (10-match period audit, 5/10/15/20 s age windows, KDE/ES/margin/grid/seed audits)
.\.venv312\Scripts\python.exe research/real_data/evaluation/week3_audit.py `
  --week2-results data/external/normalized/week2_outputs/week2_benchmark_results.json `
  --normalized-root data/external/normalized `
  --out-dir data/external/normalized/week3_outputs

# 4. Regenerate Week 2 diagnostic plots
.\.venv312\Scripts\python.exe research/real_data/evaluation/week2_plots.py `
  --results data/external/normalized/week2_outputs/week2_benchmark_results.json `
  --normalized-root data/external/normalized `
  --out-dir data/external/normalized/week2_outputs
```
