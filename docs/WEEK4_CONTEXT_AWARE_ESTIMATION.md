# GoalX Week 4 — Context-Aware Off-Screen State Estimation (`B5`)

- **Branch:** `feat/offscreen-research`
- **Starting Baseline Commit:** `88a87a3` (`research: clarify FDE boundary censoring semantics`)
- **Primary Config & Harness:** `research/real_data/configs/week4_context.json`, `research/real_data/baselines/context.py`, `research/real_data/evaluation/week4_benchmark.py`
- **Automated Causality, Leakage & Fallback Gate:** `research/real_data/evaluation/test_week4_context.py`
- **Scope:** Strictly Week 4 — causal data-availability and leakage audit, training-free non-oracle context-aware baselines (`B5_team_shape_context`, `B5_ball_delta_ablation`, `B5_team_ball_combined`), strict negative controls (`NC_shuffled_team`, `NC_shuffled_ball`), locked Week 2/3 DFL LOMO + Fortuna grouped + Metrica zero-shot evaluation, contextual strata, and honest failure-case analysis. No GNN/Transformer models, no Week 5 identity/re-entry inference, and no retuning of `B0–B4`.

---

## 1. Research Question

> **Can observable football context (causal observable ball and/or observable teammate team structure) improve off-screen player-state estimation beyond purely kinematic prediction (`B2_windowed_damped_cv`) under strict causality and zero-shot cross-dataset transfer?**

---

## 2. Data-Availability & Causality/Leakage Audit (Pre-Modeling)

Before designing `B5`, all candidate signals across all `10` benchmark matches (`7` DFL/IDSSE + `3` Metrica Sports) were audited directly on loaded 5 Hz arrays (`data/external/normalized/cache_5hz/*.npz`) under the locked `medium_broadcast` camera policy:

| Candidate Signal | Source Availability (`7` DFL / `3` Metrica) | Causal at `t`? | Broadcast-Camera Observable? | Depends on Hidden GT / Future? | Modeling Decision |
|---|---|---|---|---|---|
| **Observable Teammates (`obs_xy`, `team_ids`)** | `10/10` matches (`2` teams, `0` missing). When a target is off-screen: median `5–6` visible teammates, median `5–6` already causally co-observed in same period (`zero_coobs = 1.1%–8.3%`). | Yes (`<= t`) | Yes (team jersey color + tracked detections; known track IDs assumed per Week 2–4 scope) | No (strictly `visible_and_detected` detections; hidden GT masked to `NaN`) | **USED (`B5_team_shape_context`)** |
| **Camera-Masked Ball (`ball_obs_xy`)** | DFL: `100.0%` GT (`94.6%` visible after `0.01–0.04%` out-of-FOV + `5.4%` synthetic dropout). Metrica: `59.0%–67.8%` GT (`56.0%–64.3%` visible; `32.2%–41.0%` dead-ball `NaN`, `0.01–0.03%` out-of-FOV). | Yes (`<= t`) | Only when inside `unclipped_polygon_pitch` & detected | No after `simulate_ball_observations()` masks out-of-FOV & dropped frames to `NaN` | **USED (`B5_ball_delta_ablation`, `B5_team_ball_combined`)** |
| **Static Provider `roles` & `goalkeeper` Labels** | DFL: `22/22` German codes (`IVL`, `DML`, `TW`) + `2` GKs. Metrica `Game_1/2`: **`0/23` & `0/22` roles, `0` GK labels**. Metrica `Game_3`: incompatible English EPTS strings. | Static pre-match | No (not cross-dataset consistent) | Not reliably available across datasets | **EXCLUDED** — dynamic roles inferred online from co-observed trajectories instead |
| **Provider Events (`events.csv.gz`)** | DFL + Metrica | **No** (retrospective outcomes, end coords, coding latency) | No | Yes (future event outcomes / manual annotation) | **EXCLUDED** |
| **DFL `ball_possession` / `ball_status`** | DFL only (`0/3` Metrica) | Operator-labeled | No (full-pitch optical provider labels) | Yes (provider-derived state) | **EXCLUDED** |
| **True Ball Distance `||y_gt - b_gt||`** | Full-pitch GT | — | No | Yes (uses hidden target GT & full ball GT) | **RETROSPECTIVE DIAGNOSTIC STRATUM ONLY** (never enters inference) |

### Critical Discovery on Ball Linear Regression (Viewport Selection Bias)
An early diagnostic on two DFL Period 1 sequences (`J03WMX P1`, `J03WN1 P1`) tested causal online linear regression of $p_i(t)$ on $b(t)$ fitted on co-observed `(player, ball)` frames. It **degraded `J03WN1 P1` (`4.688 m` vs. `B2` `4.420 m`)** because co-observed `(player, ball)` frames occur *only when the player is inside the ball-centered camera frustum* ($\|p_i - b\| \lesssim 25\text{ m}$), creating severe viewport selection bias that extrapolates badly when the ball moves `50–70 m` away. Consequently, our ball ablation uses **bounded causal ball displacement since exit** (`B5_ball_delta_ablation`), which avoids out-of-distribution regression blowup.

---

## 3. Chosen Contextual Architecture (`research/real_data/baselines/context.py`)

We designed a minimal, interpretable, strictly **non-oracle** (`uses_oracle_visibility_category = False`) probabilistic Gaussian family built directly on top of the locked `B2_windowed_damped_cv` baseline:

### 3.1 `B5_team_shape_context` (Primary Candidate — Provider-Role-Free Dynamic Team Voting)
Adapting role-anchored team-centroid voting (Choi et al., 2026) to eliminate static provider role labels:
1. **Causal Online Pairwise Offsets (reset strictly at every period boundary):** Within the current period, maintain Welford running mean $\hat{\delta}_{i \leftarrow j}(t)$ and per-axis variance $\hat{s}^2_{i \leftarrow j, d}(t)$ of $p_i(t') - p_j(t')$ over all past frames $t' \le t$ where *both* target $i$ and same-team teammate $j \ne i$ were `visible_and_detected` (`obs_xy` finite).
2. **Inverse-Variance Team Voting:** When target $i$ is unobserved (`age > 0`), collect all currently visible same-team teammates $j$ with $\ge 5$ prior co-observations (`min_pair_obs = 5`). If fewer than `min_teammates = 2` qualify, team precision $= 0$ (exact bit-for-bit fallback to `B2`). Otherwise each teammate casts vote $\hat{p}_{i \leftarrow j}(t) = p_j(t) + \hat{\delta}_{i \leftarrow j}(t)$ with pair variance $\hat{v}_{ij, d}(t) = \hat{s}^2_{i \leftarrow j, d}(t) + \sigma^2_{\text{pair\_floor}}$ and weights $\tilde{w}_{ij, d} \propto 1 / \hat{v}_{ij, d}(t)$:
   $$\mu_{\text{team}, d}(t) = \sum_j \tilde{w}_{ij, d}\,\hat{p}_{i \leftarrow j, d}(t)$$
   $$v_{\text{team}, d}(t) = \underbrace{\sum_j \tilde{w}_{ij, d}\,\hat{v}_{ij, d}(t)}_{\text{irreducible pair variance}} + \underbrace{\sum_j \tilde{w}_{ij, d}(\hat{p}_{i \leftarrow j, d}(t) - \mu_{\text{team}, d}(t))^2}_{\text{inter-teammate disagreement}} + \underbrace{\frac{\sigma^2_{\text{few}}}{K}}_{\text{small-team penalty}}$$
   Preserving irreducible pair variance prevents covariance collapse even when $K = 8$ correlated teammates are visible.
3. **Generalized / Tempered Product-of-Gaussians (PoG) Fusion with `B2` *(approximate fusion rule, not an exact Bayesian posterior; see `docs/WEEK4_1_B5_SCIENTIFIC_AUDIT.md` for empirical dependence and calibration analysis)*:**
   $$P_{\text{B5}, d}(t) = \frac{1}{v_{\text{B2}}(t)} + \frac{\lambda_{\text{team}}}{v_{\text{team}, d}(t)}, \qquad \mu_{\text{B5}, d}(t) = \frac{\mu_{\text{B2}, d}(t)/v_{\text{B2}}(t) + \lambda_{\text{team}}\mu_{\text{team}, d}(t)/v_{\text{team}, d}(t)}{P_{\text{B5}, d}(t)}, \qquad \Sigma_{\text{B5}}(t) = \mathrm{diag}\!\left(P_{\text{B5}, x}^{-1}, P_{\text{B5}, y}^{-1}\right)$$
   - At short horizons (`0.4–1.0 s`), $v_{\text{B2}}$ is tiny so `B5` automatically preserves `B2`'s short-term velocity accuracy.
   - At long horizons (`3–10 s`), $v_{\text{B2}}$ grows quadratically so `B5` smoothly shifts weight toward the observed team block while sharpening uncertainty honestly.

### 3.2 Ablations & Strict Negative Controls
- **`B5_ball_delta_ablation`:** Fuses `B2` with bounded camera-masked ball displacement $\Delta b = \mathrm{clip}(b(t) - b(t_{\text{exit}}), \pm 35\text{ m})$ scaled by $[\gamma_{bx}, \gamma_{by}]$ ONLY when both current and exit ball observations are fresh (`<= 1.0 s`), with staleness-growing variance and exact `B2` fallback when the ball is invisible/stale.
- **`B5_team_ball_combined`:** Fuses `B2` + `Team` + `BallDelta` jointly via precision fusion.
- **`NC_shuffled_team` & `NC_shuffled_ball` *(diagnostic temporal perturbations)*:** Identical `B5` code and parameters with teammate or ball frames temporally permuted within each period while preserving each target player's own true causal observations (`B2` branch unchanged). Note (Week 4.1 Audit C): permuting full arrays also permutes `NaN` availability masks and breaks camera consistency; see `docs/WEEK4_1_B5_SCIENTIFIC_AUDIT.md` for stricter availability-preserving (`NC_avail_preserving_team_shuffle`, `NC_avail_preserving_ball_shuffle`) and camera-consistent (`NC_in_frame_id_swap`) negative controls.

---

## 4. Benchmark Results (`<= 10.0 s` Primary Window, Locked Week 2/3 Protocol)

All `B5` hyperparameters were tuned strictly on training matches per fold minimizing match-mean Energy Score (`tune_stride = 6`). Across **all 7/7 DFL LOMO folds unanimously**, tuning selected `B5_team: lambda_team = 1.0, pair_var_floor_m2 = 16.0`, `B5_ball: lambda_ball = 1.0, ball_gain_x = 0.30, ball_gain_y = 0.15`, and `B5_combined: lambda_ball = 0.15` (minimum grid weight on ball once team context is present).

### 4.1 Primary: DFL 7-Match LOMO (`camera_excluded_offscreen`, Match-Macro Means)

| Method (Deployable vs. Oracle*) | MDE (m) | FDE† (m) | Energy Score (m) | Gaussian NLL (nats) | `8.0 s` MDE (m) | 90% HDR Cov / Area | Point / Sample FOV Viol |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B2_windowed_damped_cv` (locked) | `4.81 ± 0.36` | `7.08 ± 0.58` | `3.55 ± 0.24` | `5.19 ± 0.19` | `9.24` | `93.3%` / `363 m²` | `3.6% / 12.8%` |
| `B3_ou_kalman` (locked, non-oracle) | `4.94 ± 0.38` | `7.21 ± 0.60` | `3.84 ± 0.20` | `5.41 ± 0.19` | `9.39` | `99.0%` / `842 m²` | `3.6% / 14.9%` |
| `B4_oracle_conditioned_fov_ablation`* | `4.84 ± 0.32` | `7.52 ± 0.56` | `3.63 ± 0.19` | `5.46` (KDE‡) | `8.98` | `98.1%` / `607 m²` | `0.12% / 0.00%`* |
| **`B5_team_shape_context` (non-oracle)** | **`4.17 ± 0.25`** | **`5.78 ± 0.38`** | **`3.09 ± 0.16`** | **`5.00 ± 0.14`** | **`7.73`** | **`94.3%` / `283 m²`** | `7.7% / 15.9%` |
| `B5_ball_delta_ablation` (non-oracle) | `4.76 ± 0.38` | `6.97 ± 0.61` | `3.50 ± 0.25` | `5.17 ± 0.19` | `9.10` | `91.3%` / `298 m²` | `3.4% / 12.7%` |
| `B5_team_ball_combined` (non-oracle) | `4.17 ± 0.25` | `5.79 ± 0.39` | `3.09 ± 0.16` | `5.00 ± 0.14` | `7.74` | `94.0%` / `276 m²` | `7.6% / 15.8%` |
| `NC_shuffled_team` (negative control) | `4.68 ± 0.34` | `6.92 ± 0.56` | `3.45 ± 0.22` | `5.14 ± 0.18` | `8.98` | `93.4%` / `336 m²` | `3.9% / 12.6%` |
| `NC_shuffled_ball` (negative control) | `5.14 ± 0.38` | `7.53 ± 0.61` | `3.77 ± 0.26` | `5.29 ± 0.19` | `9.87` | `89.3%` / `296 m²` | `4.6% / 12.8%` |

*\*B4 is an oracle-conditioned geometric ablation (`uses_oracle_visibility_category=True` + exact `V_t`). †Within-window age-window-censored episode-end error (`0.5 s` gap threshold). ‡Truncated KDE NLL on `Support \ V_t`, not comparable to unbounded Gaussian NLL.*

- **DFL `B5_team` horizons (`0.4 / 1.0 / 2.0 / 3.0 / 5.0 / 8.0 s`):** MDE `0.209 / 0.706 / 1.838 / 3.064 / 5.309 / 7.731 m` (improves over `B2` at **every** horizon; `-1.50 m` at `8.0 s`), Energy Score `0.299 / 0.717 / 1.497 / 2.318 / 3.864 / 5.568 m`, 90% HDR `99.6 / 99.4 / 98.4 / 96.4 / 91.7 / 88.8%`.
- **DFL `in_fov_detector_miss` control:** `B5_team` improves slightly over `B2` (`MDE 0.446 vs 0.458 m`, `ES 0.469 vs 0.480 m`, `NLL 1.521 vs 1.54 nats`, `90% HDR 99.1% / 18.4 m²`), confirming zero harm to short in-FOV misses.
- **DFL Full Calibration (`50 / 80 / 90 / 95%` HDR):** `B5_team` achieves `72.7% / 89.6% / 94.3% / 96.6%` (`283 m²` at 90%, `-22.1%` sharper than `B2`'s `363 m²`).

### 4.2 Secondary: Fortuna Düsseldorf Grouped Sensitivity (Disjoint Teams)
- **Train 2 non-Fortuna -> Test 5 Fortuna:** `B5_team`: **`4.30 m` MDE / `3.18 m` ES** vs. locked `B2`: `4.94 / 3.65 m` (`-0.65 m` MDE, `-0.47 m` ES); `B5_ball`: `4.91 / 3.61 m`; `B5_combined`: `4.33 / 3.20 m`.
- **Train 5 Fortuna -> Test 2 non-Fortuna:** `B5_team`: **`3.85 m` MDE / `2.87 m` ES** vs. locked `B2`: `4.46 / 3.32 m` (`-0.61 m` MDE, `-0.45 m` ES); `B5_ball`: `4.38 / 3.24 m`; `B5_combined`: `3.85 / 2.86 m`.

### 4.3 External: Metrica Sports 3-Match Zero-Shot (Zero Metrica Tuning, Zero Provider Roles)

| Method | MDE (m) | FDE† (m) | Energy Score (m) | Gaussian NLL (nats) | `8.0 s` MDE (m) | 90% HDR Cov / Area |
|---|---:|---:|---:|---:|---:|---:|
| `B2_windowed_damped_cv` (locked) | `4.18 ± 0.04` | `6.20 ± 0.12` | `3.16 ± 0.04` | `4.88 ± 0.03` | `8.18` | `95.3%` / `354 m²` |
| `B3_ou_kalman` (locked) | `4.30 ± 0.04` | `6.32 ± 0.12` | `3.50 ± 0.04` | `5.12 ± 0.04` | `8.32` | `99.5%` / `817 m²` |
| `B4_oracle_conditioned_fov_ablation`* | `4.32 ± 0.10` | `6.82 ± 0.18` | `3.33 ± 0.05` | `5.34` (KDE‡) | `8.07` | `98.7%` / `579 m²` |
| **`B5_team_shape_context` (zero-shot)** | **`3.66 ± 0.10`** | **`5.13 ± 0.16`** | **`2.74 ± 0.06`** | **`4.69 ± 0.05`** | **`6.98`** | **`96.2%` / `272 m²`** |
| `B5_ball_delta_ablation` (zero-shot) | `4.09 ± 0.05` | `6.07 ± 0.14` | `3.09 ± 0.05` | `4.85 ± 0.03` | `7.95` | `94.3%` / `315 m²` |
| `B5_team_ball_combined` (zero-shot) | `3.66 ± 0.10` | `5.12 ± 0.16` | `2.74 ± 0.06` | `4.68 ± 0.05` | `6.98` | `96.1%` / `268 m²` |
| `NC_shuffled_team` (negative control) | `4.12 ± 0.06` | `6.12 ± 0.15` | `3.09 ± 0.04` | `4.84 ± 0.03` | `8.05` | `95.2%` / `324 m²` |
| `NC_shuffled_ball` (negative control) | `4.50 ± 0.07` | `6.60 ± 0.14` | `3.34 ± 0.05` | `4.94 ± 0.03` | `8.66` | `92.2%` / `292 m²` |

### 4.4 Per-Match Consistency & Exploratory Paired Differences (`A - B < 0` Favors `A`)
No population-level statistical significance is claimed from `N = 7` DFL and `N = 3` Metrica matches; bootstrap intervals (`2,000` match resamples) are strictly exploratory:

| Comparison | Dataset | `MDE (m)` Diff (`Wins`) [Exploratory 95% Boot] | `Energy Score (m)` Diff (`Wins`) [Exploratory 95% Boot] | `FDE (m)` Diff (`Wins`) | `8.0 s MDE (m)` Diff (`Wins`) |
|---|---|---:|---:|---:|---:|
| **`B5_team - B2`** | DFL (`7`) | **`-0.636 ± 0.165` (`7/7`)** `[-0.762, -0.521]` | **`-0.463 ± 0.107` (`7/7`)** `[-0.546, -0.387]` | **`-1.294` (`7/7`)** | **`-1.504` (`7/7`)** |
| **`B5_team - B2`** | Metrica (`3`) | **`-0.513 ± 0.062` (`3/3`)** `[-0.601, -0.466]` | **`-0.415 ± 0.020` (`3/3`)** `[-0.437, -0.389]` | **`-1.066` (`3/3`)** | **`-1.197` (`3/3`)** |
| **`B5_team - B4_oracle`** | DFL (`7`) | **`-0.672 ± 0.163` (`7/7`)** `[-0.804, -0.557]` | **`-0.538 ± 0.095` (`7/7`)** `[-0.610, -0.475]` | **`-1.731` (`7/7`)** | **`-1.249` (`7/7`)** |
| **`B5_team - B4_oracle`** | Metrica (`3`) | **`-0.656 ± 0.073` (`3/3`)** `[-0.737, -0.561]` | **`-0.591 ± 0.031` (`3/3`)** `[-0.628, -0.552]` | **`-1.692` (`3/3`)** | **`-1.088` (`3/3`)** |
| **`B5_team - NC_shuffled_team`** | DFL (`7`) | **`-0.514 ± 0.137` (`7/7`)** `[-0.622, -0.417]` | **`-0.361 ± 0.094` (`7/7`)** `[-0.435, -0.296]` | **`-1.140` (`7/7`)** | **`-1.245` (`7/7`)** |
| **`B5_team - NC_shuffled_team`** | Metrica (`3`) | **`-0.462 ± 0.058` (`3/3`)** `[-0.541, -0.402]` | **`-0.347 ± 0.017` (`3/3`)** `[-0.371, -0.334]` | **`-0.985` (`3/3`)** | **`-1.062` (`3/3`)** |
| **`B5_ball - B2`** | DFL (`7`) | `-0.049 ± 0.043` (`7/7`) `[-0.085, -0.022]` | `-0.049 ± 0.027` (`7/7`) `[-0.071, -0.032]` | `-0.107` (`7/7`) | `-0.137` (`7/7`) |
| **`B5_ball - B2`** | Metrica (`3`) | `-0.086 ± 0.016` (`3/3`) `[-0.106, -0.068]` | `-0.069 ± 0.008` (`3/3`) `[-0.078, -0.058]` | `-0.127` (`3/3`) | `-0.228` (`3/3`) |
| **`B5_combined - B5_team`** | DFL (`7`) | `+0.004 ± 0.005` (`2/5`) `[-0.001, +0.008]` | `+0.001 ± 0.004` (`3/4`) `[-0.002, +0.004]` | `+0.003` (`3/4`) | `+0.010` (`2/5`) |
| **`B5_combined - B5_team`** | Metrica (`3`) | `-0.003 ± 0.001` (`3/3`) `[-0.005, -0.002]` | `-0.004 ± 0.001` (`3/3`) `[-0.005, -0.003]` | `-0.007` (`3/3`) | `-0.007` (`2/1`) |

**Per-match `B2` -> `B5_team` Energy Score (m):**
- DFL: `J03WMX: 3.512 -> 2.925`, `J03WN1: 3.129 -> 2.812`, `J03WOH: 4.008 -> 3.363`, `J03WOY: 3.548 -> 3.089`, `J03WPY: 3.559 -> 3.141`, `J03WQQ: 3.573 -> 3.130`, `J03WR9: 3.547 -> 3.172`.
- Metrica (zero-shot): `Sample_Game_1: 3.206 -> 2.817`, `Sample_Game_2: 3.108 -> 2.671`, `Sample_Game_3: 3.164 -> 2.744`.

---

## 5. Contextual Strata & Where `B5_team` Helps vs. Fails

### 5.1 Contextual Stratification (`B5_team_shape_context` vs. `B2`, Match-Macro Means)

| Stratum | DFL (`7` Matches) `N` | DFL `B2 -> B5_team` MDE / ES (`ΔES`) | Metrica (`3` Matches) `N` | Metrica `B2 -> B5_team` MDE / ES (`ΔES`) |
|---|---:|---|---:|---|
| **Age `0–2 s` (short)** | `97,844` | `0.86 -> 0.83 m` / `0.80 -> 0.78 m` (`-0.02`) | `43,313` | `0.76 -> 0.73 m` / `0.74 -> 0.73 m` (`-0.02`) |
| **Age `2–5 s` (mid)** | `112,688` | `4.04 -> 3.65 m` / `3.00 -> 2.72 m` (`-0.28`) | `48,258` | `3.58 -> 3.24 m` / `2.72 -> 2.46 m` (`-0.26`) |
| **Age `5–10 s` (long)** | `125,705` | **`8.56 -> 7.24 m` / `6.19 -> 5.22 m` (`-0.97`)** | `51,872` | **`7.59 -> 6.50 m` / `5.58 -> 4.69 m` (`-0.89`)** |
| **Weak teammates (`0–2`)** | `32,415` | `5.74 -> 5.46 m` / `4.24 -> 4.01 m` (`-0.23`) | `9,886` | `4.83 -> 4.66 m` / `3.55 -> 3.38 m` (`-0.17`) |
| **Moderate teammates (`3–4`)** | `82,841` | `5.31 -> 4.65 m` / `3.87 -> 3.38 m` (`-0.49`) | `25,650` | `4.50 -> 4.03 m` / `3.36 -> 2.95 m` (`-0.41`) |
| **Strong teammates (`5+`)** | `220,981` | **`4.47 -> 3.80 m` / `3.33 -> 2.85 m` (`-0.48`)** | `107,907` | **`4.04 -> 3.48 m` / `3.08 -> 2.64 m` (`-0.44`)** |
| **Ball observable (active play)** | `318,459` | `4.80 -> 4.17 m` / `3.55 -> 3.09 m` (`-0.46`) | `97,492` | **`4.17 -> 3.42 m` / `3.13 -> 2.58 m` (`-0.55`)** |
| **Ball unavailable (drop / dead-ball)** | `17,778` | `4.82 -> 4.25 m` / `3.58 -> 3.15 m` (`-0.43`) | `45,951` | `4.18 -> 4.15 m` / `3.22 -> 3.08 m` (`-0.15`) |
| **Retrospective near-ball (`<= 25 m`)** | `12,935` | `4.67 -> 4.12 m` / `3.52 -> 3.06 m` (`-0.45`) | `5,164` | `5.28 -> 4.56 m` / `3.89 -> 3.33 m` (`-0.56`) |
| **Retrospective far-ball (`> 25 m`)** | `323,302` | `4.81 -> 4.17 m` / `3.56 -> 3.09 m` (`-0.46`) | `97,697` | `4.10 -> 3.36 m` / `3.08 -> 2.54 m` (`-0.55`) |

- **Key Metrica open-play vs. stoppage finding:** In Metrica, `ball_unavailable` occurs predominantly during dead-ball stoppages (`32–41%` of match) where players break formation; accordingly `B5_team`'s gain concentrates strongly during active play (`ball_observable`: `-0.75 m` MDE / `-0.55 m` ES) while degrading gracefully to a tiny positive edge (`-0.03 m` MDE / `-0.15 m` ES) during stoppages.
- **Note on `NC_shuffled_team`:** Shuffling teammate frames across time removes `~78%–84%` of `B5_team`'s Energy Score gain (`-0.36 m` DFL / `-0.35 m` Metrica remains between real `B5_team` and `NC_shuffled_team`). The small residual `-0.10 m` DFL / `-0.07 m` Metrica gap between `NC_shuffled_team` and `B2` is explained by static match-mean pitch shrinkage (averaging random teammate frames + pairwise offset equals the player's own historical mean pitch zone, pulling runaway linear drifts mildly back toward the player's average zone).

### 5.2 Honest Failure-Case Analysis (`DFL-MAT-J03WMX`)
- **Major improvements on coordinated transitions:** On Week 2's documented `DFL-OBJ-J01APO` sprints, `B5_team` cut error on all three large sprints (`P2 492 s`, `30.0 m` run: `B2 9.64 -> B5 2.92 m`, end error `23.11 -> 2.50 m`; `P2 130.8 s`, `43.8 m` run: `18.00 -> 12.17 m`, end error `36.36 -> 20.41 m`; `P1 193.6 s`, `34.3 m` run: `10.03 -> 9.03 m`).
- **Four candid failure modes where `B5_team` still fails or regresses vs. `B2`:**
  1. **Individual counter-formation runs / tactical role swaps:** `DFL-OBJ-0002F5` (`P2 2055.6–2065.2 s`, `28.2 m` run, `9.5` co-observed teammates) regressed from `B2 10.69 m` (end `15.61 m`) to `B5 17.50 m` (end `30.86 m`, **`+6.80 m`**) because the player broke away from the visible team block while full-half Welford pair offsets enforced their historical formation slot.
  2. **Stationary goalkeeper dragged by attacking teammates:** `goalkeeper:DFL-OBJ-0002DR` (`P2 2909.2–2918.8 s`, `1.57 m` displacement in own box while `9.3` outfield teammates pushed upfield in the final minute) regressed from `B2 1.87 m` (end `1.02 m`) to `B5 7.01 m` (end `11.80 m`, **`+5.15 m`**) because rigid translation (`obs[j] + offset`) assumes unit displacement gain rather than a role-specific / goalkeeper-bounded gain.
  3. **Stationary weak-side outlier during a rapid team shift:** `DFL-OBJ-J01D1W` (`P2 2104.4 s`, `6.79 m` displacement, `4.8` teammates) regressed from `B2 4.34 m` to `B5 11.36 m` (`+7.03 m`).
  4. **Higher non-oracle point FOV violation (`7.7%` vs. `B2`'s `3.6%`):** Because `B5` is strictly non-oracle and does not apply `B4`'s FOV-complement truncation, pulling an off-screen player toward visible teammates occasionally moves the posterior mean across the frustum boundary.

---

## 6. Research Conclusion & Limitations

1. **Answer to Week 4 Research Question:** **Yes — observable team structure provides large, repeatable, cross-dataset improvements over purely kinematic prediction (`B2`) without neural training, static provider roles, or oracle visibility labels.** `B5_team_shape_context` improved MDE, FDE, Energy Score, Gaussian NLL, and 90% HDR sharpness on **10/10 held-out matches** (`7/7` DFL LOMO: `-0.64 m` MDE, `-0.46 m` ES, `-22%` HDR area; `3/3` Metrica zero-shot: `-0.51 m` MDE, `-0.42 m` ES, `-23%` HDR area) and outperformed even the oracle-conditioned kinematic ablation `B4` on all `10/10` matches (`-0.54 m` ES DFL / `-0.59 m` ES Metrica).
2. **Ball Context vs. Team Structure vs. Combined:** Camera-masked ball displacement alone (`B5_ball_delta_ablation`) provides a real but small gain (`-0.05 m` ES DFL / `-0.07 m` ES Metrica, confirmed against `NC_shuffled_ball`). Once observable teammate structure is modeled, adding ball displacement (`B5_team_ball_combined`) adds **negligible value (`+0.001 m` DFL / `-0.004 m` Metrica)** because visible teammates already mediate the team's collective tactical response to the ball. Therefore **`B5_team_shape_context` is the preferred minimal Week 4 baseline**.
3. **Remaining Limitations & Implications for Week 5:**
   - Known track IDs and team affiliations remain assumed (real-world re-identification and re-entry uncertainty are Week 5's core target).
   - Rigid translation (`obs[j] + offset`) over-pulls stationary goalkeepers and ignores mid-half tactical swaps (exponential forgetting or bounded-gain / pitch-clipped updates are natural future refinements).
   - `7` DFL matches (`5` sharing Fortuna Düsseldorf) and `3` Metrica matches remain too small for population-level statistical significance claims.
   - `B5` is evaluated on the synthetic projective camera simulator rather than paired real broadcast video.

---

## 7. Exact Reproduction Commands

```powershell
# 1. Run Week 4 causality, invisible-ball, fallback, period-isolation, and split-leakage tests
.\.venv312\Scripts\python.exe -m pytest -v research/real_data/evaluation/test_week4_context.py

# 2. Run full Week 4 benchmark (7 DFL LOMO + Fortuna grouped + 3 Metrica zero-shot + negative controls)
.\.venv312\Scripts\python.exe research/real_data/evaluation/week4_benchmark.py `
  --config research/real_data/configs/week4_context.json `
  --normalized-root data/external/normalized `
  --out-dir data/external/normalized/week4_outputs
```
