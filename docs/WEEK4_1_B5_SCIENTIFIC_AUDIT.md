# GoalX Week 4.1 — Scientific Audit & Robustness Validation of `B5_team_shape_context`

- **Branch:** `feat/offscreen-research`
- **Starting Baseline Commit:** `d7d4b037fea1db384475fdc2c97277d26c4d1a3e` (`research: add causal team-shape and ball context baselines`)
- **Audit Script & Reference Outputs:** `research/real_data/evaluation/week4_1_audit.py` -> Git-ignored `data/external/normalized/week4_outputs/week4_1_audit_results.json`
- **Automated Regression Gate:** `research/real_data/evaluation/test_week4_context.py` (`10/10` tests)
- **Scope:** Strictly research-integrity and robustness audit of Week 4's `B5_team_shape_context` across Audits A–F. Preserves locked `B0–B4` baselines, preserves original Week 4 `B5` behavior and outputs (`week4_benchmark_results.json`) untouched as reproducible references, performs zero tuning on held-out matches or Metrica, and introduces no Week 5 / neural / GNN / Transformer work.

---

## Executive Answer to the Central Question

> **Is `B5_team_shape_context` a mathematically solid, bias-resistant, camera-consistent foundation for GoalX's next stage — or a promising heuristic whose uncertainty calibration, co-observation assumptions, and camera consistency need further hardening first?**

**Candid Verdict:** **`B5_team_shape_context` is a genuinely strong, reproducible contextual baseline that captures real live team-structure signal — NOT an artifact of leakage or broken negative controls — but it is an approximate heuristic (not an exact Bayesian posterior) with two proven structural biases that MUST be accounted for in Week 5 rather than hidden:**

1. **What survives full scrutiny:** Even under strictly availability-preserving and camera-consistent negative controls (`Audit C`), `B5_team` improves MDE, FDE, Energy Score, Gaussian NLL, and 90% HDR sharpness on **10/10 held-out matches** (`7/7` DFL LOMO + `3/3` Metrica zero-shot), across **4/4 camera policies**, and up to **`25%` synthetic detector dropout** (`Audit F`). Roughly `~40%` of the gain comes from static player-zone shrinkage, `~40%` from live anonymous team-block translation (requiring only jersey-color team labels), and `~20%` (`-0.12 m` MDE / `-0.09 m` ES / `-0.28 m` FDE, `10/10` matches) from role-specific pairwise teammate identity.
2. **What is approximate or flawed and needs hardening:**
   - **Fusion rule (`Audit A`):** It is a *generalized / tempered product-of-Gaussians (PoG)* heuristic, not an exact Bayesian posterior. Distinct teammate votes are heavily correlated (`ρ = 0.76–0.86` in `x`, `0.56–0.69` in `y`). Surprisingly, `B2` and `TeamOnly` residuals are mildly *negatively* correlated (`ρ_x = -0.098`, `ρ_y = -0.091` on DFL), so `B5_tempered_pog` is slightly conservative (`90%` HDR `94.3%` DFL / `96.2%` Metrica) rather than catastrophically overconfident; accounting for train-only empirical `ρ` (`B5_corr_inflated`) improves proper scores on `7/7` DFL matches and `3/3` Metrica matches zero-shot, whereas worst-case Fast Covariance Intersection (`B5_fast_ci`) is excessively conservative and degrades all scores (`7/7`).
   - **Co-observation viewport selection bias & staleness (`Audit B`):** Learning pairwise offsets solely on co-observed frames induces a large, systematic **offset contraction bias** (`+9.5 to +12.3 m` true separation stretch when target is off-screen vs. co-visible; `10.4–13.4 m` mean offset shift for outfield players and `16.1–25.2 m` for goalkeepers). Furthermore, all-half Welford memory becomes stale: replacing it with causal exponential forgetting (`ema_60s`) improves **every** metric across both DFL (`MDE 4.17 -> 4.10 m`, `ES 3.09 -> 3.04 m`, `90% HDR area 283 -> 251 m²`) and Metrica zero-shot (`MDE 3.66 -> 3.58 m`, `ES 2.74 -> 2.68 m`, `272 -> 238 m²`).
   - **Camera FOV inconsistency (`Audit D`):** Because `B5` ignores negative detection evidence inside $V_t$ AND suffers from co-observation offset contraction, `7.7%` of off-screen means (rising to `9.8%–15.8%` at `5–10 s` age) and `14.2%–19.1%` of predictive probability mass fall inside the current camera frustum $V_t$.
   - **Real-video input assumptions (`Audit E`):** Known persistent `entity_ids`, clean `team_ids`, and synthetic camera geometry remain unverified on real broadcast video.

---

## 1. Mathematical Assessment of the Fusion Rule (`Audit A`)

### 1.1 Why `B5_team_shape_context` Is NOT an Exact Bayesian Posterior

Week 4 originally described `B5` as "Bayesian Gaussian precision fusion":
$$P_{\text{PoG}, d}(t) = \frac{1}{v_{\text{B2}}(t)} + \frac{\lambda_{\text{team}}}{v_{\text{team}, d}(t)}, \qquad \mu_{\text{PoG}, d}(t) = \alpha_d \mu_{\text{B2}, d}(t) + (1 - \alpha_d)\mu_{\text{team}, d}(t), \qquad \alpha_d = \frac{v_{\text{B2}}^{-1}}{P_{\text{PoG}, d}}$$

This formula yields an exact Gaussian posterior **if and only if** (i) the `B2` kinematic error $e_{\text{B2}} = y_t - \mu_{\text{B2}}$ and team-context error $e_{\text{team}} = y_t - \mu_{\text{team}}$ are conditionally independent ($\mathrm{Cov}(e_{\text{B2}}, e_{\text{team}}) = 0$), and (ii) $v_{\text{team}, d}$ equals the exact marginal error variance $\mathrm{Var}(e_{\text{team}, d})$. Neither condition holds exactly:

1. **Shared target history & common-mode deviations:** `B2` uses target $i$'s causal exit position/velocity; `TeamOnly` uses target $i$'s historical co-observed positions inside $\hat{\delta}_{i \leftarrow j}$ plus currently visible teammates. Both estimators also fail simultaneously on solo unmodeled runs, while having opposing lag/overshoot behavior during coordinated team shifts.
2. **Strongly correlated teammate votes:** Distinct teammate votes $\hat{p}_{i \leftarrow j_1}(t)$ and $\hat{p}_{i \leftarrow j_2}(t)$ share $y_{i, t}$ and team-wide tactical shifts. Treating $K$ votes as independent ($\text{var} \propto 1/K$) would collapse variance catastrophically. `B5` avoids collapse heuristically by retaining the weighted mean pair variance (`mean_pvar + spread_var + sigma_few^2 / K`), which does NOT vanish as $K \to \infty$, but still omits an explicit cross-pair covariance term.
3. **Correct terminology:** `B5_team_shape_context` (`fusion_mode="tempered_pog"`) is a **generalized / tempered product-of-Gaussians (PoG) fusion rule**. Documentation in `docs/WEEK4_CONTEXT_AWARE_ESTIMATION.md`, `research/real_data/baselines/context.py`, and `research/real_data/README.md` has been corrected accordingly.

### 1.2 Evaluated Fusion Alternatives (Strictly Zero Held-Out / Metrica Tuning)

We compared three fusion rules keeping the exact locked Week 4 `B2` and `B5_team` hyperparameters (`lambda_team = 1.0`, `pair_var_floor_m2 = 16.0`):

1. **`B5_tempered_pog` (Week 4 Reference):** Assumes $\rho = 0$: $v_{\text{PoG}, d} = (v_1^{-1} + \lambda v_2^{-1})^{-1}$.
2. **`B5_fast_ci` (Niehsen 2002 Fast Covariance Intersection — Zero Independence Assumption):** Uses convex weight $\omega_d = v_2 / (v_1 + v_2) \in (0, 1)$, giving $v_{\text{CI}, d} = (\omega_d / v_1 + (1 - \omega_d)/v_2)^{-1}$ and $\mu_{\text{CI}, d} = v_{\text{CI}, d}[(\omega_d/v_1)\mu_{\text{B2}, d} + ((1-\omega_d)/v_2)\mu_{\text{team}, d}]$. Provably conservative for *any* unknown $\rho \in [-1, 1]$ without hard-switching (unlike 1D min-trace CI, which collapses to $\omega \in \{0, 1\}$).
3. **`B5_corr_inflated` (Exact Analytical MSE Variance of PoG Mean Under Train-Estimated $\hat{\rho}$):** Retains $\mu_{\text{PoG}, d}$ and sets variance to the exact MSE of the linear blend under residual correlation $\hat{\rho}_d$:
   $$v_{\text{corr}, d} = \alpha_d^2 v_1 + (1 - \alpha_d)^2 v_2 + 2\hat{\rho}_d \alpha_d (1 - \alpha_d)\sqrt{v_1 v_2}$$
   For each DFL LOMO fold, $(\hat{\rho}_x, \hat{\rho}_y)$ is averaged strictly over the **6 training matches** (ranging `[-0.1208, -0.0815]` in `x` and `[-0.0992, -0.0839]` in `y`). Metrica zero-shot uses only the 7-match DFL mean (`rho_x = -0.0981, rho_y = -0.0907`), with **zero Metrica tuning**.

### 1.3 Fusion Comparison Results (`camera_excluded_offscreen`, `<= 10 s`, Match-Macro Means)

| Dataset | Fusion Variant | MDE (m) | FDE (m) | Energy Score (m) | Gaussian NLL (nats) | 50 / 80 / 90 / 95% HDR Cov | 90% HDR Area (m²) | Pt / Samp FOV Viol |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **DFL LOMO (`7`)** | `B5_tempered_pog` (W4 ref) | `4.170 ± 0.246` | `5.785 ± 0.353` | `3.090 ± 0.165` | `4.999 ± 0.185` | `72.7 / 89.6 / 94.3 / 96.6%` | `283.1` | `7.7% / 15.9%` |
| **DFL LOMO (`7`)** | `B5_fast_ci` (Niehsen CI) | `4.443 ± 0.308` | `6.209 ± 0.444` | `3.327 ± 0.189` | `5.134 ± 0.178` | `77.2 / 92.3 / 96.1 / 97.9%` | `416.9` | `4.6% / 14.3%` |
| **DFL LOMO (`7`)** | `B5_corr_inflated` (train $\hat{\rho}$) | `4.170 ± 0.246` | `5.785 ± 0.353` | **`3.084 ± 0.168`** | **`4.991 ± 0.190`** | `71.2 / 88.4 / 93.5 / 96.1%` | **`263.8`** | `7.7% / 15.7%` |
| **Metrica ZS (`3`)** | `B5_tempered_pog` (W4 ref) | `3.663 ± 0.100` | `5.130 ± 0.171` | `2.744 ± 0.060` | `4.688 ± 0.039` | `77.7 / 92.7 / 96.2 / 97.8%` | `272.3` | `7.7% / 16.2%` |
| **Metrica ZS (`3`)** | `B5_fast_ci` (Niehsen CI) | `3.823 ± 0.093` | `5.412 ± 0.186` | `2.952 ± 0.063` | `4.840 ± 0.036` | `82.5 / 94.8 / 97.6 / 98.7%` | `405.7` | `4.4% / 14.6%` |
| **Metrica ZS (`3`)** | `B5_corr_inflated` (DFL $\hat{\rho}$) | `3.663 ± 0.100` | `5.130 ± 0.171` | **`2.733 ± 0.060`** | **`4.669 ± 0.040`** | `76.1 / 91.8 / 95.6 / 97.4%` | **`253.2`** | `7.7% / 16.0%` |

- **Paired DFL comparison (`B5_corr_inflated - B5_tempered_pog`):** Identical MDE/FDE, beats `tempered_pog` on **`7/7` matches** for Energy Score (`-0.0064 m`), 90% HDR abs error (`-0.80 pp`), and 90% HDR area (`-19.3 m²`, `-6.8%`).
- **Paired DFL comparison (`B5_fast_ci - B5_tempered_pog`):** Loses on **`0/7` matches** for MDE (`+0.272 m`), FDE (`+0.424 m`), Energy Score (`+0.237 m`), and 90% HDR area (`+133.8 m²`). Hedging against worst-case $\rho = +1$ is mathematically safe but massively over-conservative for this problem because empirical $\rho$ is slightly negative.

### 1.4 Calibration Stratified by Evidence Age & Co-Observed Teammate Count $K$ (DFL LOMO, 90% HDR Cov / Area)

| Stratum | `B5_tempered_pog` (W4 Ref) | `B5_fast_ci` | `B5_corr_inflated` |
|---|---|---|---|
| **Age `(0, 1] s`** (`N = 51,616`) | `99.5%` / `14.9 m²` (`50%: 97.3%`) | `99.5%` / `15.2 m²` | `99.5%` / `14.6 m²` |
| **Age `(1, 3] s`** (`N = 87,923`) | `98.2%` / `104.2 m²` (`50%: 85.4%`) | `98.2%` / `117.9 m²` | `97.9%` / `99.7 m²` |
| **Age `(3, 5] s`** (`N = 70,993`) | `94.0%` / `259.3 m²` (`50%: 68.0%`) | `95.0%` / `334.8 m²` | `93.2%` / `243.7 m²` |
| **Age `(5, 10] s`** (`N = 125,705`) | **`89.6%` / `531.9 m²`** (`50%: 56.3%`) | `94.0%` / `837.3 m²` | `88.1%` / `492.2 m²` (slight `-1.9 pp` under-cov) |
| **Teammates `K = 0–1` (B2 fallback)** (`N = 15,565`) | `92.8%` / `465.3 m²` | `92.8%` / `465.3 m²` | `92.8%` / `465.3 m²` |
| **Teammates `K = 2`** (`N = 16,850`) | `92.8%` / `315.0 m²` | `95.3%` / `481.4 m²` | `91.7%` / `291.3 m²` |
| **Teammates `K = 3–4`** (`N = 82,841`) | `93.2%` / `295.2 m²` | `95.7%` / `449.9 m²` | `92.1%` / `273.1 m²` |
| **Teammates `K = 5+`** (`N = 220,981`) | `94.9%` / `263.1 m²` | `96.6%` / `395.9 m²` | `94.2%` / `243.8 m²` |

**Calibration diagnosis:** Short horizons (`(0,3] s`) inherit `B2`'s strong over-coverage (`98–99.5%` at nominal `90%`), while long horizons (`(5,10] s`) sit right near nominal (`89.6%` for `tempered_pog`, `88.1%` for `corr_inflated`). Across teammate counts $K = 2 \to 5+$, `tempered_pog` stays monotonically sharper (`315 -> 263 m²`) without collapsing below nominal (`92.8% -> 94.9%` on DFL; `95.9% -> 96.2%` on Metrica).

---

## 2. Empirical Dependence Analysis (`Audit A`)

Measured across all 10 matches on `camera_excluded_offscreen` (`<= 10 s`, `team_context_used = True`):

| Match (Dataset) | `N` (`team_used`) | `ρ(e_B2, e_team)` (`x / y`) | `ρ(vote_1, vote_2)` (`x / y`) | `TeamOnly` MDE (m) | `TeamOnly` RMSE vs Pred Std `x` (m) | `TeamOnly` RMSE vs Pred Std `y` (m) |
|---|---:|---:|---:|---:|---:|---:|
| `DFL-MAT-J03WMX` | `45,528` | `-0.198 / -0.132` | `0.840 / 0.668` | `14.00` | `11.78 / 11.00` | `10.64 / 12.70` |
| `DFL-MAT-J03WN1` | `38,961` | `-0.143 / -0.040` | `0.808 / 0.659` | `14.27` | `12.60 / 11.90` | `9.97 / 12.27` |
| `DFL-MAT-J03WOH` | `44,860` | `-0.180 / -0.128` | `0.858 / 0.600` | `14.97` | `13.35 / 11.51` | `10.42 / 12.74` |
| `DFL-MAT-J03WOY` | `48,188` | `-0.068 / -0.113` | `0.764 / 0.572` | `13.48` | `12.23 / 11.41` | `9.05 / 11.94` |
| `DFL-MAT-J03WPY` | `49,111` | `-0.061 / -0.058` | `0.756 / 0.605` | `14.48` | `12.48 / 11.81` | `10.75 / 13.21` |
| `DFL-MAT-J03WQQ` | `46,474` | `-0.076 / -0.098` | `0.831 / 0.653` | `14.84` | `12.53 / 11.77` | `11.06 / 12.80` |
| `DFL-MAT-J03WR9` | `47,550` | `+0.038 / -0.066` | `0.794 / 0.562` | `13.71` | `11.75 / 11.69` | `10.14 / 12.72` |
| **`DFL Mean (7)`** | — | **`-0.098 / -0.091`** | **`0.807 / 0.617`** | **`14.25`** | **`12.39 / 11.58`** | **`10.29 / 12.63`** |
| `Sample_Game_1` (Met) | `46,676` | `-0.149 / -0.108` | `0.821 / 0.634` | `14.89` | `12.03 / 11.45` | `11.75 / 13.25` |
| `Sample_Game_2` (Met) | `44,327` | `-0.136 / -0.049` | `0.776 / 0.636` | `13.28` | `11.04 / 10.85` | `10.93 / 12.48` |
| `Sample_Game_3` (Met) | `48,346` | `-0.101 / -0.156` | `0.839 / 0.690` | `13.85` | `10.72 / 10.92` | `11.66 / 12.93` |

**Three key findings:**
1. **Inter-teammate vote correlation is very high (`0.76–0.86` in `x`, `0.56–0.69` in `y`)** across all 10 matches, proving mathematically that teammate votes are far from independent and justifying `B5`'s irreducible pair-variance floor (`mean_pvar` not divided by $K$).
2. **`TeamOnly` alone is weak (`13.3–15.0 m` MDE) and mildly anisotropic in calibration:** It slightly under-predicts longitudinal uncertainty (`pred_std_x` is `~6.5%` below `rmse_x` on DFL — directly explained by Audit B's `1.1–1.3×` off-screen `x`-variance inflation!) while slightly over-predicting lateral uncertainty (`pred_std_y` is `~23%` above `rmse_y`).
3. **`B2` and `TeamOnly` errors are weakly anti-correlated (`ρ_x = -0.098, ρ_y = -0.091` on DFL; strongest at `(2,5] s`: `-0.152 / -0.149` and `K=5+`: `-0.110 / -0.129`):** Because `B2` stays anchored at the exit point while `TeamOnly` moves with the visible team block, their errors partially cancel when blended — explaining why `B5` (`4.17 m` MDE) dramatically beats both `B2` (`4.81 m`) and `TeamOnly` (`14.25 m`)!

---

## 3. Co-Observation Selection-Bias Analysis (`Audit B`)

Strictly on the evaluation side using full-pitch ground truth across all 10 matches, we compared true pairwise offsets $d_{ij}(t) = p_i(t) - p_j(t)$ during **co-visible frames** (`i` visible & `j` visible) versus **target-offscreen frames** (`i` camera-excluded & `j` visible, requiring `>= 25` frames in each condition per pair):

| Match | Pairs | Mean / Med / P90 $\|\Delta\mu\|$ (m) | Mean Sep Stretch `off - covis` (m) | Med Var Ratio `x / y` (`off / covis`) | GK Mean $\|\Delta\mu\|$ / Stretch (m) | Outfield Mean $\|\Delta\mu\|$ / Stretch (m) |
|---|---:|---:|---:|---:|---:|---:|
| `DFL-MAT-J03WMX` | `628` | `12.64 / 11.49 / 20.81` | `+10.81` | `1.08 / 1.01` | `21.40 / +20.06` | `11.88 / +10.01` |
| `DFL-MAT-J03WN1` | `538` | `11.15 / 10.10 / 19.73` | `+9.64` | `1.23 / 1.18` | `19.45 / +18.38` | `10.37 / +8.82` |
| `DFL-MAT-J03WOH` | `628` | `14.19 / 13.12 / 23.19` | `+12.33` | `1.12 / 1.02` | `22.86 / +21.39` | `13.44 / +11.55` |
| `DFL-MAT-J03WOY` | `604` | `11.01 / 10.49 / 17.29` | `+9.52` | `1.17 / 0.99` | `16.05 / +14.69` | `10.57 / +9.06` |
| `DFL-MAT-J03WPY` | `611` | `11.95 / 10.85 / 20.20` | `+10.10` | `1.23 / 1.05` | `20.33 / +18.83` | `11.22 / +9.34` |
| `DFL-MAT-J03WQQ` | `598` | `13.93 / 13.62 / 21.65` | `+12.28` | `1.27 / 1.01` | `20.93 / +19.33` | `13.31 / +11.65` |
| `DFL-MAT-J03WR9` | `574` | `13.42 / 11.71 / 21.25` | `+11.51` | `1.19 / 1.03` | `18.95 / +17.42` | `12.92 / +10.98` |
| `Sample_Game_1` | `557` | `11.93 / 10.74 / 20.00` | `+10.38` | `1.19 / 1.19` | `n/a` (no GK label) | `11.93 / +10.38` |
| `Sample_Game_2` | `519` | `12.30 / 10.87 / 20.81` | `+10.89` | `1.16 / 1.21` | `n/a` (no GK label) | `12.30 / +10.89` |
| `Sample_Game_3` | `627` | `12.54 / 11.06 / 21.55` | `+11.02` | `1.19 / 1.19` | `25.22 / +24.01` | `11.44 / +9.90` |

- **Geometric mechanism (proven across 10/10 matches):** Jointly visible pairs `(i, j)` are truncated by the ~`30–40 m` broadcast viewport $V_t$. Whenever target $i$ exits $V_t$ while teammate $j$ remains inside $V_t$, their true Euclidean separation is systematically **`+9.5 to +12.3 m` larger** (`+14.7 to +24.0 m` for goalkeepers!) than their co-observed historical mean, and longitudinal offset variance is **`1.08–1.27×` larger**.
- **Direct link to Week 4 `DFL-MAT-J03WMX` failure targets:** `goalkeeper:DFL-OBJ-0002DR` exhibits a **`24.27 m`** mean absolute co-observation shift across 25 teammate pairs; `player:DFL-OBJ-0002F5` exhibits **`15.00 m`** (`J01APO`: `12.72 m`; `J01D1W`: `11.07 m`). Co-observation contraction bias simultaneously explains both goalkeeper over-pulling AND `B5`'s elevated point FOV violation rate (`Audit D`)!

---

## 4. Temporal-Staleness Sensitivity (`Audit B`)

Using strictly causal online updates with locked `lambda_team = 1.0, pair_var_floor_m2 = 16.0` (zero retuning):

| Dataset | Pair-Memory Mode | MDE (m) | FDE (m) | Energy Score (m) | Gaussian NLL (nats) | 90% HDR Cov / Area |
|---|---|---:|---:|---:|---:|---:|
| **DFL LOMO (`7`)** | `all_history` (W4 Welford ref) | `4.170 ± 0.246` | `5.785 ± 0.353` | `3.090 ± 0.165` | `4.999 ± 0.185` | `94.3%` / `283.1 m²` |
| **DFL LOMO (`7`)** | `rolling_300s` (hard 5-min window) | `4.168 ± 0.247` | `5.767 ± 0.361` | `3.085 ± 0.166` | `4.994 ± 0.185` | `94.1%` / `275.2 m²` |
| **DFL LOMO (`7`)** | `ema_180s` (3-min half-life) | `4.107 ± 0.263` | `5.636 ± 0.368` | `3.046 ± 0.178` | `4.975 ± 0.192` | `93.3%` / `252.4 m²` |
| **DFL LOMO (`7`)** | **`ema_60s` (1-min half-life)** | **`4.099 ± 0.264`** | **`5.622 ± 0.372`** | **`3.040 ± 0.179`** | **`4.971 ± 0.192`** | **`93.2%` / `251.0 m²`** |
| **Metrica ZS (`3`)** | `all_history` (W4 Welford ref) | `3.663 ± 0.100` | `5.130 ± 0.171` | `2.744 ± 0.060` | `4.688 ± 0.039` | `96.2%` / `272.3 m²` |
| **Metrica ZS (`3`)** | `rolling_300s` (hard 5-min window) | `3.681 ± 0.087` | `5.133 ± 0.168` | `2.748 ± 0.056` | `4.682 ± 0.038` | `95.9%` / `262.9 m²` |
| **Metrica ZS (`3`)** | `ema_180s` (3-min half-life) | `3.587 ± 0.096` | `4.971 ± 0.176` | `2.683 ± 0.062` | `4.640 ± 0.039` | `95.4%` / `239.1 m²` |
| **Metrica ZS (`3`)** | **`ema_60s` (1-min half-life)** | **`3.579 ± 0.095`** | **`4.961 ± 0.174`** | **`2.678 ± 0.061`** | **`4.637 ± 0.039`** | **`95.3%` / `237.9 m²`** |

**Failure-episode staleness check (`DFL-MAT-J03WMX`, Period 2 MDE):**
- `weak_side_J01D1W` (`2104–2114 s`): `all_history 11.36 m` -> `rolling_300s 10.89 m` -> **`ema_60s 9.48 m`** (`-1.88 m`).
- `gk_late_push_0002DR` (`2909–2919 s`): `all_history 7.01 m` -> `rolling_300s 7.56 m` -> **`ema_60s 6.07 m`** (`-0.94 m`).
- `counter_run_0002F5` (`2055–2066 s`): `all_history 17.50 m` vs `rolling_300s 18.94 m` vs `ema_60s 17.83 m` (does NOT improve — proving that sudden 28 m counter-formation solo sprints are unobservable *instantaneous deviations*, not stale history).

**Finding:** All-history Welford offsets genuinely suffer from mid-half tactical drift. Exponential forgetting (`ema_60s` / `ema_180s`) improves every metric on both DFL and Metrica zero-shot (`-0.07 to -0.08 m` MDE, `-0.05 to -0.07 m` ES, `-11% to -13%` sharper 90% HDR closer to nominal) without dropping rare pairs like hard-window `rolling_300s`. (We preserve `all_history` as the locked Week 4 reference and flag `ema_60s` as a validated upgrade candidate for Week 5.)

---

## 5. Negative-Control Validity & Mechanism Decomposition (`Audit C`)

### 5.1 Critique of Week 4 Controls (`NC_shuffled_team`, `NC_shuffled_ball`)

Week 4's `NC_shuffled_team` and `NC_shuffled_ball` permuted full observation tensors `obs_xy[perm]` / `ball_obs[perm]` across time. That simultaneously scrambled `NaN` visibility masks, altering $K(t)$, reducing co-observation counts, and producing camera-inconsistent observations. Therefore, Week 4's `NC_shuffled_*` runs should be classified as **diagnostic temporal perturbations**, not clean availability-matched negative controls.

### 5.2 Stronger Availability-Preserving & Camera-Consistent Controls (10/10 Matches)

| Method / Control | Classification | Preserves `NaN` Mask & $K(t)$? | Camera-Consistent? | DFL LOMO (`7`) MDE / FDE / ES / NLL | Metrica ZS (`3`) MDE / FDE / ES / NLL |
|---|---|---|---|---|---|
| `B2_windowed_damped_cv` | Purely kinematic baseline | Yes | Yes | `4.81 / 7.08 / 3.55 / 5.19` | `4.18 / 6.20 / 3.16 / 4.88` |
| `NC_shuffled_team` (W4) | *Diagnostic perturbation* | **No** | **No** | `4.68 / 6.92 / 3.45 / 5.14` | `4.12 / 6.12 / 3.09 / 4.84` |
| **`NC_avail_preserving_team_shuffle`** | **Valid temporal-alignment control** | **Yes** | No (past vis pos) | `4.56 / 6.73 / 3.36 / 5.11` | `4.03 / 6.00 / 3.03 / 4.81` |
| **`NC_in_frame_id_swap`** | **Valid role-identity control** | **Yes** | **Yes** (exact $V_t$ set) | `4.29 / 6.07 / 3.18 / 5.04` | `3.75 / 5.35 / 2.83 / 4.74` |
| **`B5_team_shape_context`** | **Full non-oracle estimator** | **Yes** | **Yes** | **`4.17 / 5.78 / 3.09 / 5.00`** | **`3.66 / 5.13 / 2.74 / 4.69`** |
| `NC_shuffled_ball` (W4) | *Diagnostic perturbation* | **No** | **No** | `5.14 / 7.53 / 3.77 / 5.29` | `4.50 / 6.60 / 3.34 / 4.94` |
| **`NC_avail_preserving_ball_shuffle`** | **Valid ball temporal control** | **Yes** | No (past vis ball) | `5.15 / 7.53 / 3.78 / 5.29` | `4.36 / 6.45 / 3.27 / 4.93` |

- **Paired wins (`B5_team` vs `NC_avail_preserving_team_shuffle`):** **`7/7` DFL** (`-0.389 m` MDE, `-0.949 m` FDE, `-0.273 m` ES, `-33.5 m²` HDR area) and **`3/3` Metrica** (`-0.370 m` MDE, `-0.867 m` FDE, `-0.284 m` ES, `-33.5 m²` HDR area).
- **Paired wins (`B5_team` vs `NC_in_frame_id_swap`):** **`7/7` DFL** (`-0.118 m` MDE, `-0.284 m` FDE, `-0.089 m` ES, `-22.1 m²` HDR area) and **`3/3` Metrica** (`-0.091 m` MDE, `-0.223 m` FDE, `-0.085 m` ES, `-25.5 m²` HDR area).

### 5.3 Three-Component Decomposition of `B5_team`'s Gain Over `B2`

| Component | Isolating Contrast | DFL (`7`) ΔMDE / ΔES (% of ES gain) | Metrica (`3`) ΔMDE / ΔES (% of ES gain) |
|---|---|---:|---:|
| **1. Static spatial-zone shrinkage** | `B2 -> NC_avail_preserving_team_shuffle` | `-0.247 m / -0.190 m` (`41%`) | `-0.143 m / -0.131 m` (`32%`) |
| **2. Live anonymous team-block translation** | `NC_avail_preserving_team_shuffle -> NC_in_frame_id_swap` | `-0.271 m / -0.183 m` (`40%`) | `-0.279 m / -0.199 m` (`48%`) |
| **3. Role-specific pairwise teammate identity** | `NC_in_frame_id_swap -> B5_team` | `-0.118 m / -0.089 m` (`19%`, `7/7`) | `-0.091 m / -0.085 m` (`20%`, `3/3`) |
| **Total `B5_team` gain over `B2`** | `B2 -> B5_team` | **`-0.636 m / -0.463 m` (`100%`)** | **`-0.513 m / -0.415 m` (`100%`)** |

**Major scientific insight for GoalX:** Roughly **`~80%`** of `B5_team`'s total improvement over `B2` requires **only anonymous jersey-color team labels** (static zone + live visible team-block motion), surviving even when individual teammate identities inside $V_t$ are randomly scrambled! Exact pairwise teammate identity contributes a real, consistent **`~20%`** additional improvement (`10/10` matches).

---

## 6. Camera Visibility Consistency Analysis (`Audit D`)

Auditing `B5_team` (`camera_excluded_offscreen`, `<= 10 s`, 32 MC samples/record for mass inside `unclipped_polygon_pitch` $V_t$):

| Match | `N` | Point FOV Viol | Mean Mass in $V_t$ | Med / P90 Mass in $V_t$ | Frac `>50%` Mass in $V_t$ | Pt Viol by Age `(0,2] / (2,5] / (5,10] s` | Pt Viol by $K$ `0-2 / 3-4 / 5+` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DFL-MAT-J03WMX` | `46,990` | `7.51%` | `14.38%` | `3.1% / 43.8%` | `6.58%` | `3.1 / 6.8 / 11.7%` | `3.0 / 6.7 / 8.2%` |
| `DFL-MAT-J03WN1` | `41,623` | `10.00%` | `19.13%` | `12.5% / 50.0%` | `8.65%` | `4.1 / 8.7 / 15.8%` | `7.9 / 9.5 / 10.6%` |
| `DFL-MAT-J03WOH` | `46,881` | `6.50%` | `14.30%` | `3.1% / 43.8%` | `6.00%` | `3.2 / 5.6 / 9.8%` | `5.2 / 5.7 / 7.1%` |
| `DFL-MAT-J03WOY` | `49,497` | `6.53%` | `15.38%` | `6.3% / 43.8%` | `6.12%` | `2.8 / 5.9 / 10.0%` | `4.2 / 7.5 / 6.6%` |
| `DFL-MAT-J03WPY` | `50,510` | `7.96%` | `15.93%` | `6.3% / 46.9%` | `7.31%` | `2.9 / 6.7 / 13.2%` | `5.6 / 6.8 / 8.7%` |
| `DFL-MAT-J03WQQ` | `50,411` | `7.70%` | `15.45%` | `6.3% / 46.9%` | `6.85%` | `3.4 / 6.5 / 12.3%` | `5.2 / 6.7 / 8.3%` |
| `DFL-MAT-J03WR9` | `50,325` | `7.94%` | `16.26%` | `6.3% / 46.9%` | `7.19%` | `2.9 / 6.3 / 13.2%` | `5.8 / 6.9 / 8.8%` |
| `Sample_Game_1` | `48,255` | `8.60%` | `17.20%` | `9.4% / 46.9%` | `7.99%` | `3.4 / 7.4 / 13.8%` | `8.9 / 8.3 / 8.6%` |
| `Sample_Game_2` | `45,879` | `7.39%` | `17.26%` | `9.4% / 46.9%` | `6.86%` | `3.0 / 6.5 / 12.0%` | `4.6 / 6.6 / 7.8%` |
| `Sample_Game_3` | `49,309` | `7.17%` | `14.18%` | `3.1% / 43.8%` | `6.29%` | `3.1 / 6.5 / 11.4%` | `8.1 / 7.8 / 7.0%` |

**Root-cause diagnosis:**
1. Point FOV violation quadruples with evidence age (`~3%` at `0–2 s` -> **`9.8%–15.8%`** at `5–10 s`) and rises with strong teammate visibility ($K = 5+$ in `6/7` DFL matches) because stronger team precision pulls the fused mean harder toward visible teammates inside $V_t$ while **Audit B's co-observation contraction bias** underestimates true off-screen separation!
2. Top violating players include documented failure-case outlier `DFL-OBJ-0002F5` (`11.27%` point violation over `1,091` targets in `J03WMX`, #3 highest in match; highest is `000191` at `19.28%`).
3. **Principled future non-oracle visibility likelihood (NOT oracle `B4`):** Without knowing whether a missing detection is an off-screen player or an in-FOV miss, causal camera geometry $V_t$ and a non-oracle miss probability $p_{\text{miss}} \in (0, 1)$ (plus optional crowd/occlusion map) induce an exact Bayes likelihood for the event "no detection of track $i$ at time $t$":
   $$p(x_t \mid \text{no\_det}_{i, t}, V_t, \mathcal{H}_{<t}) \propto p_{\text{B5}}(x_t \mid \mathcal{H}_{<t}) \cdot \Big[p_{\text{miss}}\,\mathbf{1}[x_t \in V_t] + 1\cdot\mathbf{1}[x_t \notin V_t]\Big]$$
   Unlike oracle `B4` (which sets $p_{\text{miss}} = 0$ exclusively on retrospectively known `camera_excluded_offscreen` records), this non-oracle soft likelihood applies identically to *all* unobserved tracks: at short ages when $p_{\text{B5}}$ is concentrated inside $V_t$ (typical `in_fov_detector_miss`), posterior mass remains inside $V_t$; at longer ages when $p_{\text{B5}}$ straddles the frustum boundary, probability mass is smoothly down-weighted inside $V_t$ by $p_{\text{miss}}$ without falsely zeroing genuine in-FOV misses.

---

## 7. Explicit Input Assumptions & Real-Video Deployment Gap (`Audit E`)

| Input / Assumption | Current Benchmark Supply | Real Broadcast Video Status | Impact on `B5` if Relaxed |
|---|---|---|---|
| **Persistent `entity_ids` across re-entry** | Exact provider tracking IDs (0 ID switches across periods) | **Unavailable** — tracks break on every FOV exit; re-entry requires appearance/jersey/kinematic re-ID | Pairwise offsets reset or corrupt on ID swaps; Audit C shows `~80%` of gain still survives using anonymous team-block motion |
| **Clean `team_ids` (`HOME` / `AWAY`)** | Exact provider team labels (`10/10` matches) | **Feasible (~92–97%)** via jersey-color clustering, noisy for goalkeepers / dark shadows / referees | Occasional team misassignment adds outlier votes; robust Huber/trimmed voting recommended |
| **Camera frustum $V_t$ & ground-plane `obs_xy`** | Exact synthetic projective camera (`0 m` homography error) | **Noisy (`0.5–2.0 m` projection error)** from broadcast pitch-line/keypoint homography, worse near touchlines | Adds ~`1–4 m²` observation noise floor to `obs_sigma_m` and `pair_var_floor_m2` |
| **Detector dropout & occlusion** | Stationary 2-state Markov dropout independent of crowding | **Non-uniform** — concentrated in penalty-box crowds, motion blur, and camera whip-pans | Violates constant-$p_{\text{miss}}$ assumption in any future non-oracle visibility filter |
| **Pitch dimensions & period boundaries** | Exact match metadata (`105 × 68 m` etc.) | Known from stadium / kickoff detection | Low risk |

**Modules still required for an end-to-end broadcast-video GoalX system:** (1) player/ball detector & broadcast pitch homography estimator with uncertainty, (2) jersey-based team + goalkeeper/referee classifier, (3) Week 5 multi-hypothesis / soft-assignment re-entry identity association, and (4) non-oracle soft negative-detection visibility filter.

---

## 8. Camera-Policy & Synthetic Dropout Robustness (`Audit F`, `DFL-MAT-J03WMX`)

All runs on `DFL-MAT-J03WMX` (`eval_stride = 4`, locked `B2` and `B5_team` parameters, `camera_excluded_offscreen`, `<= 10 s`):

### 8.1 Four Broadcast Camera Policies

| Camera Policy | Offscreen Frac | Med In-FOV Players | `B2` MDE / ES / NLL / 90% Area | `B5_team` MDE / ES / NLL / 90% Area | `B5 - B2` ΔMDE / ΔES | `B5` Pt FOV Viol |
|---|---:|---:|---|---|---:|---:|
| `tight_follow` | `46.4%` | `12` | `5.54 / 4.06 / 5.26 / 365 m²` | **`4.29 / 3.15 / 4.90 / 276 m²`** | **`-1.25 / -0.91 m`** | `5.9%` |
| `medium_broadcast` | `30.8%` | `16` | `4.78 / 3.51 / 5.03 / 362 m²` | **`3.95 / 2.92 / 4.79 / 278 m²`** | **`-0.83 / -0.59 m`** | `7.5%` |
| `high_lag_broadcast` | `32.1%` | `16` | `4.64 / 3.43 / 5.01 / 374 m²` | **`4.04 / 2.99 / 4.82 / 286 m²`** | **`-0.60 / -0.44 m`** | `8.4%` |
| `wide_tactical` | `15.3%` | `20` | `3.63 / 2.78 / 4.75 / 355 m²` | **`3.33 / 2.55 / 4.62 / 278 m²`** | **`-0.30 / -0.23 m`** | `8.9%` |

`B5_team` outperforms `B2` on **all 4/4 camera policies**, with gains scaling monotonically as broadcast framing tightens (`-0.30 m` MDE in `wide_tactical` up to **`-1.25 m` MDE / `-0.91 m` ES** in `tight_follow`).

### 8.2 Synthetic Player Detector Dropout Sensitivity (`medium_broadcast`, `DFL-MAT-J03WMX`)

| Configured `miss_rate` | Realized In-FOV Miss Frac | `B2` MDE / ES / NLL / 90% Cov | `B5_team` MDE / ES / NLL / 90% Cov | `B5 - B2` ΔMDE / ΔES |
|---:|---:|---|---|---:|
| `0.00` | `0.0%` | `4.73 / 3.47 / 5.00 / 94.2%` | **`3.92 / 2.90 / 4.76 / 95.6%`** | `-0.81 / -0.57 m` |
| `0.05` (primary) | `3.5%` | `4.78 / 3.51 / 5.03 / 93.8%` | **`3.95 / 2.92 / 4.79 / 95.4%`** | `-0.83 / -0.59 m` |
| `0.15` | `10.4%` | `4.92 / 3.60 / 5.09 / 93.1%` | **`4.07 / 3.01 / 4.85 / 94.8%`** | `-0.84 / -0.59 m` |
| `0.25` | `17.2%` | `5.07 / 3.71 / 5.16 / 92.2%` | **`4.20 / 3.10 / 4.92 / 94.1%`** | **`-0.86 / -0.61 m`** |

Degradation under heavy `25%` detector dropout is smooth (`+0.28 m` MDE / `+0.20 m` ES from `0% -> 25%`), 90% HDR stays well-calibrated (`94.1%`), and `B5`'s edge over `B2` actually widens slightly because averaging over $K \ge 2$ visible teammates buffers individual missed detections.

---

## 9. Failure-Case Synthesis

Audits A, B, and D unify the four documented `B5` failure modes into three distinct physical mechanisms:

1. **Goalkeeper & anchor-player over-pulling (`DFL-OBJ-0002DR`, `+5.15 m` regression):** Driven directly by **Audit B's `24.27 m` co-observation offset shift** combined with rigid unit translation (`obs[j] + offset`) — goalkeepers are only co-observed with outfield teammates when play is near their own box, so rigid translation falsely drags them upfield during attacking transitions (`ema_60s` softens this by `-0.94 m`, but cannot eliminate unit-gain bias).
2. **Weak-side / mid-half tactical drift (`DFL-OBJ-J01D1W`, `+7.03 m` regression):** Partially driven by **stale all-half offsets** — `ema_60s` cuts episode error from `11.36 m -> 9.48 m` (`-1.88 m`).
3. **Unobservable sudden solo counter-formation runs (`DFL-OBJ-0002F5`, `+6.80 m` regression, `11.27%` FOV violation):** Neither `all_history` (`17.50 m`), `rolling_300s` (`18.94 m`), nor `ema_60s` (`17.83 m`) fixes this because a sudden 28 m individual breakaway while off-screen violates team-block rigidity instantaneously — a genuine physical observability ceiling of a single broadcast camera.

---

## 10. Classification of Findings & Recommended Next Step

### 10.1 Explicit Scientific Classification

| Status | Audited Claim / Finding |
|---|---|
| **Validated** | `B5_team_shape_context` beats `B2`, `NC_avail_preserving_team_shuffle`, and `NC_in_frame_id_swap` on `10/10` matches (`7/7` DFL LOMO + `3/3` Metrica zero-shot); `~80%` of gain arises from static zone + anonymous team-block translation and `~20%` from role-specific pairwise identity; gains hold across `4/4` camera policies and up to `25%` synthetic dropout. |
| **Valid but conditional on assumptions** | All current metrics are conditioned on known persistent `entity_ids`, clean `team_ids`, synthetic projective camera geometry, and synthetic Markov dropout (`N = 7` DFL with `5` Fortuna matches + `N = 3` Metrica; no population-level statistical significance claimed). |
| **Approximate / requiring recalibration** | `B5_tempered_pog` is an approximate generalized PoG rule (not an exact Bayesian posterior); distinct teammate votes correlate strongly (`0.56–0.86`); `B2` & `TeamOnly` residuals are mildly anti-correlated (`-0.098 / -0.091`); `all_history` Welford offsets become stale vs. `ema_60s`; `B5` suffers from `+9.5–12.3 m` co-observation separation contraction (`16–25 m` for GKs) and `7.7%` point / `15.9%` mass FOV violations. |
| **Unsupported by current evidence** | Calling `B5` an exact Bayesian posterior; treating Week 4's `NaN`-scrambling `NC_shuffled_*` as clean availability-matched controls; claiming end-to-end broadcast-video readiness or real-world goalkeeper/counter-run accuracy. |
| **Requires future research** | (1) Relaxing persistent `entity_ids` via Week 5 re-entry identity association; (2) evaluating non-oracle soft negative-detection likelihood (`p_miss > 0`) to reduce `V_t` mass violations without oracle labels; (3) addressing co-observation offset contraction & bounded/sub-unit gain for anchor/goalkeeper trajectories; (4) verifying whether a compact learned model beats `B5 (ema_60s)` meaningfully enough to justify neural complexity. |

### 10.2 Recommended Next Research Direction (Week 5 Entry Criteria)

Before training any neural model in Week 5, treat **`B5_team` with exponential forgetting (`ema_60s`)** (and optionally train-only empirical-`ρ` covariance calibration) as the upgraded training-free benchmark bar (`DFL ~4.10 m MDE / ~3.04 m ES`; `Metrica ~3.58 m / ~2.68 m`), and prioritize:
1. **Identity & re-entry layer (Week 5 primary):** Test how `B5` degrades when track IDs break on FOV exit (leveraging Audit C's discovery that anonymous team-block translation preserves ~80% of contextual gain!).
2. **Non-oracle soft visibility likelihood (`p_miss > 0`):** Evaluate whether a simple calibrated negative-detection reweighting resolves Audit D's `7.7%` point / `15.9%` mass FOV violations without harming `in_fov_detector_miss`.
3. **Conditional learned model gate:** Only pursue a compact learned model if it demonstrably improves over `B5 (ema_60s)` on co-observation bias / non-unit anchor gain (especially goalkeepers and long-horizon transitions) under the locked DFL LOMO + Metrica zero-shot protocol.

---

## 11. Visual Outputs

The complete offline visual showcase covering Weeks 0–4.1 lives at:

- **Offline Gallery:** `reports/visualizations/through-week4/index.html`
- **Provenance Manifest:** `reports/visualizations/through-week4/manifest.json`
- **Shareable Archive (local, Git-ignored):** `reports/visualizations/GoalX_Visual_Progress_Through_Week4.zip`
- **Permanent Weekly Standard:** `docs/EXPERIMENT_OUTPUT_STANDARD.md`

Included static figures (`reports/visualizations/through-week4/images/`, PNG + SVG):
1. `01_main_performance_comparison` — DFL LOMO and Metrica zero-shot comparison (`B2`, Week 4 `B5`, Week 4.1 `corr_inflated` & `ema_60s`).
2. `02_per_match_improvement` — Paired per-match MDE and Energy Score shifts across all `7/7` DFL and `3/3` Metrica matches.
3. `03_prediction_horizon_analysis` — Error and Energy Score growth across `0.4–8.0 s` horizons (`B2`, `B3`, `B4*`, `B5`).
4. `04_uncertainty_calibration` — `50/80/90/95%` HDR calibration curves, sharpness area, and age/teammate-count strata.
5. `05_coobservation_selection_bias` — Co-visible vs. off-screen offset contraction across all 10 matches, goalkeeper stretch (`16–25 m`), and `J03WMX` targets.
6. `06_temporal_memory_and_fusion` — Temporal memory (`all_history`, `rolling_300s`, `ema_180s`, `ema_60s`), fusion rules (`tempered_pog`, `corr_inflated`, `fast_ci`), and Audit C 3-way decomposition.
7. `07_camera_visibility_consistency` — `B2` vs. `B5` FOV violations, predictive mass inside `V_t`, age growth, and accuracy vs. consistency across 4 camera policies.
8. `08_policy_and_dropout_robustness` — 4-policy and `0%–25%` synthetic detector-dropout robustness on `DFL-MAT-J03WMX`.
9. `09_failure_cases_pitch_diagrams` — Pitch diagrams for `DFL-OBJ-0002F5`, `goalkeeper:DFL-OBJ-0002DR`, and `DFL-OBJ-J01D1W`.
10. `10_research_summary_infographic` — Single-page scientific overview infographic through Week 4.1.

Included tracking-based simulated-camera animations (`reports/visualizations/through-week4/videos/`, 1280×720 H.264 MP4 + 640×360 GIF previews, local):
1. `01_full_pitch_state_reconstruction` — Full-pitch 22-player replay with moving camera frustum (`DFL-OBJ-0002AU`).
2. `02_coordinated_team_movement` — Coordinated `30.0 m` team shift (`DFL-OBJ-J01APO`, `B2 23.1 m -> B5 2.5 m` end error).
3. `03_counter_formation_failure` — Individual breakaway regression (`DFL-OBJ-0002F5`, `+6.80 m` regression).
4. `04_goalkeeper_late_push_failure` — Stationary goalkeeper dragged by attacking teammates (`DFL-OBJ-0002DR`, `+5.15 m` regression).

---

## 12. Exact Reproduction Commands

```powershell
# 1. Run Week 4 + Week 4.1 unit, causality, fusion-mode, EMA/rolling-window & control tests (10 tests)
.\.venv312\Scripts\python.exe -m pytest -v research/real_data/evaluation/test_week4_context.py

# 2. Run full Week 4.1 scientific audit (Audits A-F across all 10 matches + J03WMX policy/dropout sweeps)
.\.venv312\Scripts\python.exe research/real_data/evaluation/week4_1_audit.py `
  --normalized-root data/external/normalized `
  --out-dir data/external/normalized/week4_outputs
```
