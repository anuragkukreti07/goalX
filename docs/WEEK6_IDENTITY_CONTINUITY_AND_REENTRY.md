# GoalX Week 6 — Identity Continuity & Probabilistic Re-Entry Association

- **Branch:** `feat/offscreen-research`
- **Starting Baseline Commit:** `cf5fed0a43fa76f273fb061885507ecc762210a9` (Week 5.1 Scientific Closure Audit)
- **Primary Modules & Config:**
  - `research/real_data/configs/week6_identity.json`
  - `research/real_data/identity/fragmentation.py` (strictly isolated anonymous tracklet fragmentation)
  - `research/real_data/identity/dormant_state.py` (online dormant identity & `B2`/`B5`/`B5_neg_ev` manager)
  - `research/real_data/identity/association.py` (`R0–R5` baselines, Hungarian 1-to-1 MAP + JPDA bipartite marginals)
  - `research/real_data/identity/metrics.py` (association, confidence, abstention, and downstream spatial metrics)
  - `research/real_data/identity/soccernet_level_b.py` (real 1080p SoccerNet GSR loader & causal RGB crop descriptor)
  - `research/real_data/evaluation/week6_benchmark.py` (Level A 10-match benchmark & ablations)
  - `research/real_data/evaluation/week6_level_b_soccernet.py` (Level B 58-sequence + 15-crop-sequence benchmark)
- **Automated Verification Gate:** `research/real_data/evaluation/test_week6_identity.py` (`7/7` tests) + `test_showcase_visualizations.py`
- **Authoritative Results Files (Git-ignored):**
  - `data/external/normalized/week6_outputs/week6_level_a_results.json` (Level A: 7 DFL LOMO + 3 Metrica zero-shot)
  - `data/external/normalized/week6_outputs/week6_level_b_soccernet_results.json` (Level B: 58 real SoccerNet GSR sequences)
- **Visual Showcase:** `reports/visualizations/week6/index.html` (`manifest.json`, `6` PNG/SVG figures, `1` 1280×720 MP4 + GIF replay, `GoalX_Week6_Identity_Reentry.zip`)

---

## Executive Answers to the Five Required Questions

1. **Can GoalX preserve player identity across camera exits and re-entries without persistent ground-truth IDs?**
   - **Yes — substantially for short/medium gaps (`<= 5 s`) and partial-field exits, with clear fundamental limits beyond `10 s` without visual Re-ID.**
   - On **Level A** (`103,576` fragmented re-entries across `7` DFL LOMO + `3` Metrica zero-shot matches, `5%` corrupted team labels, uncertain estimated cameras, **zero persistent IDs**): `R5_global_bipartite` achieves **`91.5%` F1** (`93.8%` precision, `5.8%` false rate, `0.012` ECE) on DFL and **`93.3%` F1** (`94.7%` precision, `5.1%` false rate, `0.010` ECE) on Metrica — beating `R1_nearest_position` on **`10/10` matches** (`+6.0 / +6.2 pp` F1) and cutting false matches **`2.5×`** (`14.3% → 5.8%` DFL; `12.8% → 5.1%` Metrica), with **zero duplicate same-frame assignments** (`0` vs `381` collisions in independent `R4`).
   - On genuine **off-screen camera exits only** (`camera_excluded_offscreen`, `N = 23,764` DFL), `R5` achieves **`69.7%` correct, `81.4%` precision, `14.4%` honest abstention, `15.9%` false** (versus `99.0%` correct on short `in_fov_detector_miss` gaps).
   - On **Level B** (`58` real 1080p SoccerNet GSR broadcast sequences, `774` real disappearance → re-entry events), geometry-only `R5` cuts false matches **`4.7×`** vs `R1` (`36.3% → 7.8%`, precision `58.2% → 79.3%`), and adding strictly causal 1080p torso+shorts RGB crop descriptors (`R5_visual_appearance_no_team`, **zero ground-truth team labels**) beats geometry-only `R5` on **`15/15` real broadcast clips** (`F1 43.5% → 59.0%`, `Top-1 58.6% → 66.9%`, `NLL 2.04 → 1.68 nats`).
2. **When should GoalX confidently associate, and when should it abstain?**
   - **Confidently associate** when `P_marg(I_j | T_k, H_t)` is high (typically gaps `<= 2–5 s`, well-separated dormant priors, consistent team/visual appearance): sweeping `R5`'s abstention threshold on DFL LOMO gives **`97.6%` accepted accuracy at `86.6%` coverage (`τ = 0.65`)**, **`98.8%` at `81.3%` coverage (`τ = 0.80`)**, and **`99.4%` at `76.2%` coverage (`τ = 0.90`)**.
   - **Abstain (`I_unknown`)** when gaps exceed **`5–10 s`** (`> 10 s`: `31.6%` abstention, `41.1%` correct, `60.0%` precision at `τ = 0.40`), when multiple same-team players cross off-screen (`multi >= 3` simultaneous re-entries: `16.3%` abstention), or when appearance/team cues are unavailable on real broadcast clips (`49.3%` abstention in geometry-only Level B). Forcing a match destroys precision and corrupts downstream team-context memory.
3. **How much does identity association improve downstream full-pitch reconstruction?**
   - **Dramatically — recovering `88–90%` of the gap to oracle persistent-ID tracking.** Without re-entry association (`R0`), fragmented tracklets lose co-observed teammate history so downstream off-screen `B5+NegEv` MDE collapses to **`5.491 m` (DFL) / `4.961 m` (Metrica)**. `R5_global_bipartite` (with zero persistent IDs and 5% corrupted team cues) brings downstream `B5+NegEv` MDE down to **`4.051 m` (DFL)** and **`3.570 m` (Metrica)** — recovering **`-1.440 m` (`88.3%`)** on DFL and **`-1.391 m` (`90.2%`)** on Metrica toward the oracle persistent-ID upper bound (`3.861 / 3.419 m`), leaving only a **`+0.15–0.19 m`** identity-uncertainty gap!
4. **How much of the result is still dependent on synthetic assumptions?**
   - **Level A** still relies on simulated broadcast camera trajectories, simulated AR(1) homography noise (`1.5 m / 1.5°`), stationary synthetic Markov detector dropout (`5%`), clean pitch coordinates during visible frames, and a synthetic noisy team-label channel (no RGB video exists in DFL/Metrica).
   - **Level B** uses real 1080p RGB frames, real broadcast camera exits, real visual occlusions, and causal image crops — **but** still uses SoccerNet GSR ground-truth `bbox_image` and ground-truth calibrated `bbox_pitch` rather than a live detector and live image-derived homography, and SoccerNet GSR lacks hidden off-screen ground truth.
5. **What is the next largest obstacle to real broadcast deployment (Level C)?**
   - Replacing ground-truth boxes/homographies and simple color histograms with an **end-to-end calibrated perception front-end**: (a) live broadcast pitch-keypoint/line homography estimation with shot-cut/replay gating and calibrated per-frame uncertainty $(\hat{\sigma}_u, \hat{\sigma}_v)$, (b) live multi-object detection & short-range visual tracking under real crowd occlusion, and (c) unsupervised online visual team clustering + jersey-number / deep Re-ID embeddings to break long-gap (`> 5–10 s`) same-team symmetry.

---

## 1. Pre-Implementation Data Audit & Three Evidence Levels

Inspecting all local assets under `data/external/` established exactly what signals are genuinely present:

| Dataset (Local On-Disk Asset) | RGB Broadcast Frames? | Player Boxes & Visual Crops? | Full-Pitch Off-Screen GT? | Persistent GT IDs? | Camera / Pitch Coordinates | Evidence Level Role |
|---|---|---|---|---|---|---|
| **DFL/IDSSE** (`7` matches, ~90 min each) | **No** | **No** | **Yes** (`5 Hz` cached, `25 Hz` raw) | **Yes** (eval-only) | Simulated projective camera + AR(1) noise | **Level A** (DFL 7-match LOMO) |
| **Metrica Sports** (`3` matches, ~90 min each) | **No** | **No** | **Yes** (`5 Hz` cached, `25 Hz` raw) | **Yes** (eval-only) | Simulated projective camera + AR(1) noise | **Level A** (Zero-shot external) |
| **SoccerNet GSR 2024 Valid** (`valid.zip`, `11.17 GB`) | **Yes** (`43,500` real 1080p JPEGs, `58` clips × `30 s`) | **Yes** (`bbox_image`, `1,222` tracks, **`773–774`** real gaps `>= 0.4 s`) | **No** (visible players only) | **Yes** (`track_id`, eval-only) | `bbox_pitch` / `bbox_pitch_raw` (`category_id=6` camera unused in `SNGS-081`; pitch lines in `category_id=5`) | **Level B** (Real broadcast crops & exits) |
| **SoccerTrack v2** (`data/external/soccertrack-v2`) | **No** (empty `.cache`; gated, untouched) | **No** | **No** | **No** | — | Not used (gated) |

**Strict Evidence-Level Separation:**
- **Level A (Synthetic Fragmentation):** Full-pitch DFL (`7` matches) + Metrica (`3` matches) fragmented into randomized anonymous tracklets (`TRK_XXXXXX`) whenever a player exits the simulated camera or suffers detector dropout. Strictly `appearance_vecs = None` (zero fabricated embeddings).
- **Level B (Real Broadcast Visible-Player Tracking):** Real `1080p` RGB frames and real camera exits/occlusions from SoccerNet GSR `valid.zip` (`58` sequences geometry-only; `15` top sequences with `2,250` decoded 1080p frames extracting strictly causal 57-dim torso+shorts HSV/Lab histograms). Geometry-only, appearance-assisted (zero GT team labels), and annotated-team diagnostics are kept strictly separate.
- **Level C (Real Deployment Pipeline — NOT Claimed):** Requires live detection, live image-derived homography with uncertainty + shot-cut gating, online visual team clustering, and Re-ID/jersey recognition on raw broadcast streams.

---

## 2. Fragmentation Protocol, Dormant State & Probabilistic Association (`R0–R5`)

### 2.1 Strict Non-Leakage Fragmentation (`identity/fragmentation.py`)
- Preprocessing splits every entity's contiguous visible runs into fresh local tracklets with randomized IDs (`TRK_XXXXXX`) and randomly shuffles per-frame observation order so array indices, ID sort order, and team tokens (`T0`, `T1`) carry zero persistent identity information.
- Inference receives ONLY `FragmentedPeriodStream` (`AnonymousFrameObservation`: `tracklet_ids`, `positions_xy`, `noisy_team_ids`, optional Level B `appearance_vecs`, sanitized `est_camera`). `FragmentationGroundTruth` (`tracklet_to_entity`, gap causes, full-pitch GT) is strictly evaluation-only.
- **Primary Level A team noise:** `noisy_team_5pct` (`5%` correlated per-tracklet team flip + `2%` drop), never assuming clean team labels as guaranteed.

### 2.2 Dormant Identity Hypotheses & Non-Recursive Spatial Propagation (`identity/dormant_state.py`)
- Disappearing identities transition from `active` to `dormant` (never deleted prematurely, retained up to `90 s`), maintaining last reliable position/velocity, Dirichlet-smoothed Bayesian team belief $P(c_j \mid \mathcal{H}_t)$, causal visual template (Level B only), and online Welford co-observed pairwise offsets **learned strictly among online identity hypotheses** (zero persistent IDs!).
- Spatial variance grows strictly monotonically with evidence age (`test_dormant_uncertainty_grows_monotonically_with_age`).
- Respecting Week 5.1 §11.4, Week 5 negative evidence (`p_det = 0.92`, `9×9` GH) is applied **non-recursively**: for re-entry scoring at frame `t`, we apply `est_camera[t-1]` to the causal `B5` prior and propagate one kinematic diffusion step (`+0.36 m²`) forward to frame `t`.

### 2.3 Probabilistic Posterior, Explicit `I_unknown`, and Global Bipartite Matching (`identity/association.py`)
For newly appearing anonymous tracklet $T_k$ at position $y_k$ and eligible dormant hypotheses $j \in \mathcal{D}_t$:

$$\ell_{k,j} = \log \mathcal{N}(y_k; \mu_j, \Sigma_j) + \log P_{\text{kin}}(y_k \mid x_{\text{last},j}, \Delta t_j) + \log P_{\text{team}}(\tilde{c}_k \mid \mathcal{H}_j) + \log P_{\text{app}}(f_k \mid \mathcal{H}_j) - 0.015\min(\Delta t_j, 60)$$

$$\ell_{k,\text{unk}} = \log \pi_{\text{unk}} - \log(L \cdot W) - \log C$$

- **`R0_no_reentry`**: Every tracklet spawns a new ID.
- **`R1_nearest_position`**: Greedy nearest Euclidean distance to `B2` mean within kinematic gate.
- **`R2_mahalanobis_b5_negev`**: Greedy minimum Mahalanobis distance under `B5+NegEv` (`χ² <= 16.0`, geometry-only).
- **`R3_team_context_aware`**: Greedy maximum log-likelihood above uniform background (with noisy team cue).
- **`R4_probabilistic_unknown`**: Independent softmax posterior $P(I_j \mid T_k, \mathcal{H}_t)$ with explicit $I_{\text{unknown}}$ and abstention threshold $\tau_{\text{accept}}$.
- **`R5_global_bipartite`**: Exact global 1-to-1 MAP assignment via Hungarian algorithm on the `K × (M + K)` augmented cost matrix + exact JPDA-style bipartite marginal probabilities (exact joint 1-to-1 enumeration for connected components $K_c \le 6$, Sinkhorn doubly-stochastic marginals for $K_c > 6$), accepting only if $P_{\text{marg}}(I_{\hat{j}} \mid T_k, \mathcal{H}_t) \ge \tau_{\text{accept}}$, else abstaining (`I_unknown`).

---

## 3. Level A Results — 10 Full-Pitch Matches (`7` DFL LOMO + `3` Metrica Zero-Shot)

Train-only two-stage DFL LOMO tuning unanimously selected **`unknown_log_prior = -3.5`** (interior optimum on `[-5.0, -3.5, -2.0, -0.5]` minimizing `assoc_nll_nats`) and **`tau_accept = 0.40`** (maximizing F1 on `[0.40, 0.50, 0.60, 0.70]`) across **7/7 DFL folds**, transferred zero-shot to Metrica (**zero Metrica tuning**).

### 3.1 Primary: DFL 7-Match LOMO (`71,768` Re-Entries, `5%` Noisy Team, Uncertain Camera, Match-Macro)

| Method | Correct ↑ | False ↓ | Missed/Abst | Precision ↑ | Recall ↑ | F1 ↑ | Top-1 ↑ | Assoc NLL ↓ | ECE ↓ | Downstream `B5+NE` MDE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_no_reentry` | `0.0%` | `0.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | n/a | n/a | `5.491 m` |
| `R1_nearest_position` | `85.4%` | `14.3%` | `0.3%` | `85.6%` | `85.4%` | `85.5%` | `85.5%` | `1.397` | `0.012` | `4.103 m` |
| `R2_mahalanobis_b5_negev` | `77.8%` | `21.6%` | `0.5%` | `78.2%` | `77.8%` | `78.0%` | `85.4%` | `1.170` | `0.020` | `4.386 m` |
| `R3_team_context_aware` | `89.9%` | `9.0%` | `1.2%` | `90.9%` | `89.9%` | `90.4%` | `89.7%` | `0.877` | `0.009` | `4.095 m` |
| `R4_probabilistic_unknown` | `88.3%` | **`4.9%`** | `6.8%` | **`94.7%`** | `88.3%` | `91.4%` | `90.4%` | **`0.670`** | `0.023` | `4.075 m` |
| **`R5_global_bipartite`** | **`89.3%`** | **`5.8%`** | `4.9%` | `93.8%` | **`89.3%`** | **`91.5%`** | **`90.7%`** | `0.674` | **`0.012`** | **`4.051 m`** |
| `R5_geometry_only_no_team` | `84.9%` | `5.6%` | `9.5%` | `93.8%` | `84.9%` | `89.1%` | `87.5%` | `0.890` | `0.023` | `4.095 m` |
| *Oracle Persistent-ID UB†* | *100%* | *0%* | *0%* | *100%* | *100%* | *100%* | *100%* | *—* | *—* | **`3.861 m`** |

### 3.2 External: Metrica 3-Match Zero-Shot (`31,808` Re-Entries, `0` Metrica Tuning, Match-Macro)

| Method | Correct ↑ | False ↓ | Missed/Abst | Precision ↑ | Recall ↑ | F1 ↑ | Top-1 ↑ | Assoc NLL ↓ | ECE ↓ | Downstream `B5+NE` MDE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_no_reentry` | `0.0%` | `0.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | n/a | n/a | `4.961 m` |
| `R1_nearest_position` | `87.0%` | `12.8%` | `0.2%` | `87.1%` | `87.0%` | `87.1%` | `87.2%` | `1.266` | `0.011` | `3.620 m` |
| `R2_mahalanobis_b5_negev` | `80.5%` | `19.1%` | `0.4%` | `80.7%` | `80.5%` | `80.6%` | `87.5%` | `0.945` | `0.020` | `3.859 m` |
| `R3_team_context_aware` | `92.0%` | `7.1%` | `0.9%` | `92.7%` | `92.0%` | `92.4%` | `91.8%` | `0.687` | `0.009` | `3.651 m` |
| `R4_probabilistic_unknown` | `91.2%` | **`4.4%`** | `4.4%` | **`95.3%`** | `91.2%` | `93.2%` | `92.5%` | **`0.517`** | `0.020` | `3.574 m` |
| **`R5_global_bipartite`** | **`92.0%`** | **`5.1%`** | `2.9%` | `94.7%` | **`92.0%`** | **`93.3%`** | **`92.8%`** | `0.525` | **`0.010`** | **`3.570 m`** |
| `R5_geometry_only_no_team` | `88.0%` | `5.4%` | `6.6%` | `94.2%` | `88.0%` | `91.0%` | `90.0%` | `0.689` | `0.024` | `3.559 m` |
| *Oracle Persistent-ID UB†* | *100%* | *0%* | *0%* | *100%* | *100%* | *100%* | *100%* | *—* | *—* | **`3.419 m`** |

**Key Paired & Integrity Findings (DFL + Metrica):**
- **`R5` vs `R1`:** **`10/10` match wins** on F1 (`+6.0 pp` DFL, `+6.2 pp` Metrica) and false re-entry rate (`-8.5 pp` DFL, `-7.7 pp` Metrica).
- **`R5` vs `R3`:** **`10/10` match wins** on false re-entry rate (`-3.1 pp` DFL, `-2.0 pp` Metrica) and **`7/7` DFL wins** on precision (`+2.9 pp`).
- **`R5` vs `R4`:** **`7/7` DFL wins** on F1, halves ECE (`0.023 → 0.012`), and eliminates **`381` same-frame duplicate assignment collisions** (`R4: 381` vs `R5: 0`)! Note honestly that `R4`'s slightly higher abstention gives marginally lower false rate (`4.9%` vs `5.8%`) and `-0.004 nats` NLL (`5/7` folds) because exact JPDA explaining-away sharpens posteriors over competing candidates.
- **Additional DFL `R5` continuity stats:** Brier score `0.133`, ID-switch rate `11.1%` (vs `100%` for `R0`), cluster purity `70.2%`, fragmentation ratio `10.36×` (reflecting `3,479` honest abstentions across `71,768` re-entries over 90-minute halves).

### 3.3 Stratified Breakdown by Gap Duration, Gap Cause, Simultaneous Re-Entries & Role (`R5`, DFL LOMO)

| Stratum | Pooled `N` | Correct ↑ | False ↓ | Abstained | Precision ↑ | Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Gap `(0, 0.5] s` | `18,703` | **`99.6%`** | `0.3%` | `0.1%` | `99.7%` | `99.6%` |
| Gap `(0.5, 2] s` | `34,235` | **`98.6%`** | `1.1%` | `0.2%` | `98.9%` | `98.7%` |
| Gap `(2, 5] s` | `6,141` | `86.5%` | `9.2%` | `4.4%` | `90.4%` | `88.2%` |
| Gap `(5, 10] s` | `4,664` | `66.4%` | `21.2%` | `12.4%` | `75.7%` | `70.9%` |
| **Gap `> 10 s`** | `8,025` | **`41.1%`** | **`27.3%`** | **`31.6%`** | `60.0%` | `49.5%` |
| **Cause: `camera_excluded_offscreen` (hard)** | `23,764` | **`69.7%`** | **`15.9%`** | **`14.4%`** | **`81.4%`** | — |
| Cause: `in_fov_detector_miss` (short) | `47,927` | `99.0%` | `0.8%` | `0.1%` | `99.2%` | — |
| Simultaneous: `single (1)` | `46,558` | `92.3%` | `4.7%` | `3.0%` | `95.2%` | — |
| Simultaneous: `pair (2)` | `18,376` | `87.8%` | `6.9%` | `5.3%` | `92.7%` | — |
| **Simultaneous: `multi (>= 3)`** | `6,834` | `73.0%` | `10.7%` | **`16.3%`** | `87.1%` | — |
| Role: `outfield` / `goalkeeper` | `67,337 / 4,431` | `89.1% / 92.1%` | `6.0% / 3.8%` | `4.9% / 4.1%` | `93.7% / 96.1%` | — |

### 3.4 Coverage-vs-Accuracy Abstention Frontier (`R5`, DFL LOMO)

| Threshold `τ` | `0.10` | `0.40` *(F1 opt)* | `0.50` | `0.60` | `0.65` | `0.70` | `0.80` | `0.90` | `0.95` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Coverage (% accepted)** | `99.8%` | `95.3%` | `91.8%` | `88.2%` | `86.6%` | `84.9%` | `81.3%` | `76.2%` | `70.8%` |
| **Accepted Accuracy (%)** | `90.9%` | `93.8%` | `95.6%` | `97.0%` | **`97.6%`** | `98.0%` | **`98.8%`** | **`99.4%`** | **`99.6%`** |

### 3.5 Ablations on `DFL-MAT-J03WMX` (Team Corruption, Spatial Prior & 4 Camera Policies)

- **Team-Label Corruption (`R5`):** Graceful degradation from `0%` clean (`94.4%` F1, `4.3%` false, `0.460` NLL, `3.837 m` DS MDE) → `5%` (`92.3%`, `6.0%`, `0.611`, `3.837 m`) → `15%` (`90.6%`, `6.6%`, `0.730`, `3.881 m`) → `30%` (`89.3%`, `6.8%`, `0.803`, `3.951 m`) → `no_team` (`89.7%` F1, `5.1%` false, `0.852` NLL, downstream `B5+NE` drops to `4.797 m` because `B5` requires team grouping to average teammates).
- **Spatial Prior Inside `R5`:** `B2` (`91.8%` F1, `0.6538 nats`) → `B5` (`92.5%` F1, `0.6242 nats`) → **`B5_neg_ev` (`92.9%` F1, `0.5538 nats`, `-0.100 nats` over `B2`!)**, proving Weeks 4 and 5 directly improve re-entry association quality.
- **Four Broadcast Camera Policies (`R1 → R5` F1 / False Rate):**
  - `tight_follow`: `77.7% → 86.7%` F1 (`22.0% → 8.9%` false)
  - `medium_broadcast`: `87.3% → 92.9%` F1 (`12.5% → 5.2%` false)
  - `high_lag_broadcast`: `87.2% → 93.0%` F1 (`12.5% → 5.2%` false)
  - `wide_tactical`: `94.8% → 97.0%` F1 (`5.1% → 2.4%` false)
- **Corrupted vs. Clean Downstream Identity Consequence:** In `R1` and `R2`, identities that experienced a false match suffer **`+0.41 to +0.90 m`** worse downstream `B5+NegEv` MDE than uncorrupted identities (`4.105 vs 3.700 m` in `R1`; `4.398 vs 3.502 m` in `R2`), demonstrating concrete incorrect team-context propagation from false matches.

---

## 4. Level B Results — Real 1080p Broadcast Footage (SoccerNet GSR 2024 Valid)

Strictly separated from Level A, evaluated directly on real `1080p` broadcast sequences in `data/external/soccernet-gsr-2024/valid.zip` (`5 Hz` subsampled, zero synthetic camera frustum):

### 4.1 All `58` Real Broadcast Sequences (`774` Real Re-Entries — Geometry-Only, Zero Team Labels)

| Method (Geometry-Only, Zero Team Labels) | Correct ↑ | False ↓ | Abstained | Precision ↑ | Recall ↑ | F1 ↑ | Top-1 ↑ | Top-3 ↑ | Assoc NLL ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_no_reentry` | `0.0%` | `0.0%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | n/a | n/a |
| `R1_nearest_position` | `59.8%` | **`36.3%`** | `4.0%` | `58.2%` | `59.8%` | `58.9%` | `60.3%` | `75.0%` | `2.977` | `0.209` |
| `R2_mahalanobis_b2` | `55.8%` | `37.2%` | `7.0%` | `57.5%` | `55.8%` | `56.5%` | `59.4%` | `73.8%` | `3.095` | `0.233` |
| `R4_probabilistic_unknown_geom` | `42.9%` | **`7.6%`** | `49.5%` | `79.0%` | `42.9%` | `52.8%` | `62.5%` | `81.0%` | `2.089` | **`0.128`** |
| **`R5_global_bipartite_geom`** | `42.9%` | **`7.8%`** | `49.3%` | **`79.3%`** | `42.9%` | `52.9%` | **`63.1%`** | **`81.1%`** | **`2.070`** | `0.130` |

### 4.2 Top-`15` Real 1080p Broadcast Clips (`343` Real Re-Entries, `2,250` Decoded RGB Frames)

| Method (Strictly Separated Evidence Modalities) | Correct ↑ | False ↓ | Abstained | Precision ↑ | F1 ↑ | Top-1 ↑ | Assoc NLL ↓ | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1_nearest_position` *(geom only)* | `58.1%` | **`39.0%`** | `2.9%` | `57.8%` | `58.0%` | `57.3%` | `3.137` | `0.583` |
| `R5_global_bipartite_geom` *(geom only, 0 team)* | `30.5%` | **`3.4%`** | `66.1%` | **`90.4%`** | `43.5%` | `58.6%` | `2.043` | `0.531` |
| **`R5_visual_appearance_no_team`** *(real 1080p crops, 0 GT team)* | **`48.1%`** | **`7.3%`** | `44.6%` | **`84.9%`** | **`59.0%`** | **`66.9%`** | **`1.683`** | **`0.443`** |
| `R5_geom_plus_annotated_team_diag` *(annotated team diag†)* | `70.6%` | `4.8%` | `24.6%` | `91.1%` | `78.6%` | `81.3%` | `0.979` | `0.249` |
| `R5_visual_app_plus_annotated_team_diag` *(crops + team diag†)* | `73.8%` | `6.5%` | `19.6%` | `89.5%` | `80.3%` | `83.5%` | `0.929` | `0.250` |

- **Real visual appearance payoff (`15/15` sequence wins):** Extracting strictly causal 57-dim torso+shorts HSV/Lab histograms from real `1080p` broadcast crops (zero neural training, zero future frames, zero ground-truth team labels) beats geometry-only `R5` on **`15/15` clips** (`+15.5 pp` F1, `+17.6 pp` correct recall, `-0.36 nats` NLL) and beats `R1` on F1 while slashing false matches **`5.3×` (`39.0% → 7.3%`)**.
- **Level B → Level C boundary:** SoccerNet GSR supplies annotated `bbox_image` and calibrated `bbox_pitch` and lacks off-screen ground truth; real deployment still needs live detection, live homography calibration + uncertainty, and stronger visual Re-ID / jersey recognition to close the remaining gap to `80.3%+` F1.

---

## Visual Outputs

Per `docs/EXPERIMENT_OUTPUT_STANDARD.md`, Week 6's complete offline visual showcase is at:

- **Offline HTML Gallery:** `reports/visualizations/week6/index.html`
- **Provenance Manifest & README:** `reports/visualizations/week6/manifest.json`, `reports/visualizations/week6/README.md`
- **Shareable Archive (local, Git-ignored):** `reports/visualizations/GoalX_Week6_Identity_Reentry.zip`

Static scientific figures (`reports/visualizations/week6/images/`, PNG 200 DPI + SVG):
1. `01_level_a_method_ladder_and_downstream` — Full `R0–R5` ladder on DFL LOMO & Metrica zero-shot showing F1, false-match suppression, association NLL, precision, and downstream off-screen `B5+NegEv` MDE recovery toward the oracle persistent-ID upper bound.
2. `02_gap_duration_and_abstention_pareto` — Outcome breakdown across gap durations (`0–0.5 s` through `> 10 s`) and causes (`off-screen` vs `in-FOV miss`), coverage-vs-accuracy Pareto frontier under abstention threshold `τ`, and hard strata (simultaneous re-entries, crowd proximity, role).
3. `03_ablations_team_noise_prior_policies` — Robustness ablations on `DFL-MAT-J03WMX`: `0%–30%` team-label corruption + full drop, spatial prior progression (`B2 → B5 → B5+NegEv`), and all 4 camera policies (`R1` vs `R5`).
4. `04_level_b_real_soccernet_gsr` — Strictly separated Level B real SoccerNet GSR broadcast results across all 58 sequences (geometry-only) and top-15 real `1080p` crop sequences showing `15/15` sequence wins from causal visual appearance.
5. `05_pitch_reentry_cases_accepted_simultaneous_abstained` — Three real `DFL-MAT-J03WMX` Period 2 pitch snapshots showing dormant `B5+NegEv` uncertainty ellipses, anonymous tracklets (`TRK_XXXXXX`), candidate probabilities, an accepted re-entry, a simultaneous multi-player 1-to-1 assignment, and an honest ambiguous-crossing abstention (with evaluation-only GT verification).
6. `06_downstream_corruption_and_recovery` — Per-match paired false-match reduction (`R1 → R5`) and downstream full-pitch MDE recovery (`R0 → R5 → Persistent-ID UB`) across all 10 held-out matches.

Data-driven pitch animation (`reports/visualizations/week6/videos/`, local Git-ignored):
1. `01_identity_continuity_reentry_replay.{mp4,gif}` — 15-second `1280×720` H.264 MP4 (`5 fps = 1.0×` real-time) + `640×360` GIF replay on `DFL-MAT-J03WMX` Period 2 showing visible anonymous tracklets, growing dormant `B5+NegEv` 90% ellipses, noisy estimated frustum, and live global bipartite re-entry decision log (explicitly labeled simulated camera + eval-only GT).

---

## 5. Exact Reproduction Commands

```powershell
# 1. Run Week 6 causality, permutation-invariance, 1-to-1, unknown, abstention & appearance tests
.\.venv312\Scripts\python.exe -m pytest -v research/real_data/evaluation/test_week6_identity.py

# 2. Run Level A 10-match synthetic fragmentation benchmark (7 DFL LOMO + 3 Metrica zero-shot + ablations)
.\.venv312\Scripts\python.exe research/real_data/evaluation/week6_benchmark.py

# 3. Run Level B real SoccerNet GSR broadcast benchmark (58 clips + 15 real 1080p RGB crop clips)
.\.venv312\Scripts\python.exe research/real_data/evaluation/week6_level_b_soccernet.py

# 4. Generate Week 6 visual showcase (6 PNG/SVG + 1 MP4/GIF + offline HTML + manifest + ZIP)
.\.venv312\Scripts\python.exe research/real_data/visualisation/build_week6_showcase.py
```
