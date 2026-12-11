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
- **Authoritative Results Files (Git-ignored):**
  - `data/external/normalized/week6_outputs/week6_level_a_results.json` (locked original Week 6 Level A: 7 DFL LOMO + 3 Metrica zero-shot)
  - `data/external/normalized/week6_outputs/week6_level_b_soccernet_results.json` (locked original Week 6 Level B: 58 real SoccerNet GSR sequences)
  - `data/external/normalized/week6_outputs/week6_1_closure_audit_results.json` (Week 6.1 closure audit: temporally aligned filter, full-distribution NLL/Brier, Williams-Lau BP telemetry, score ablations, and Level B 3-fold grouped CV)
- **Automated Verification Gate:** `research/real_data/evaluation/test_week6_identity.py` (`11/11` tests) + `test_showcase_visualizations.py` (`5/5` tests)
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

- **Honest Level B Precision/Coverage Trade-Offs (NOT universal improvements):**
  - Across **all 58 real sequences (`774` real re-entries)**, geometry-only `R5` cuts false matches **`4.7×`** vs `R1` (`36.3% → 7.8%`, precision `58.2% → 79.3%`), **but has lower aggregate F1 (`52.9%` vs `58.9%`)** because it abstains much more frequently (`49.3%` vs `4.0%`) when geometry without kit/team cues is ambiguous.
  - The **15 appearance sequences (`343` real re-entries)** were **selected by highest re-entry count rather than randomly sampled**, so these numbers do not claim generalization to every broadcast clip. At default `appearance_beta = 10, tau = 0.65`, causal torso+shorts RGB crops raise F1 (`43.5% → 59.0%`, `15/15` clips) **while increasing false re-entry rate from `3.4% → 7.3%`** (a precision/coverage trade-off, not a free lunch; see Section 6.5 for 3-fold grouped sequence-level CV showing that NLL-calibrated `beta = 4.0, tau = 0.65` gains `+5.1 pp` F1 and `-0.133 nats` with zero false-rate increase!).
- **Level B → Level C boundary:** SoccerNet GSR supplies annotated `bbox_image` and ground-truth calibrated `bbox_pitch` (never GoalX live detection or live homography) and lacks hidden off-screen ground truth; real deployment still requires live detection, live homography calibration + uncertainty, shot-cut gating, and stronger visual Re-ID / jersey recognition.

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

# 4. Run Week 6.1 scientific closure audit (temporal alignment, full-dist NLL/Brier, BP telemetry, score ablations, Level B 3-fold CV)
.\.venv312\Scripts\python.exe research/real_data/evaluation/week6_1_closure_audit.py

# 5. Run Week 6.1.1 R5 candidate-graph & assignment consistency audit (DFL + Metrica + Level B + J03WMX pruning ablation)
.\.venv312\Scripts\python.exe research/real_data/evaluation/week6_1_1_consistency_audit.py

# 6. Generate Week 6 visual showcase (6 PNG/SVG + 1 MP4/GIF + offline HTML + reproducible provenance manifest + ZIP)
.\.venv312\Scripts\python.exe research/real_data/visualisation/build_week6_showcase.py
```

---

## 6. Week 6.1 Scientific Closure Audit

This focused closure audit (`research/real_data/evaluation/week6_1_closure_audit.py`, authoritative output `data/external/normalized/week6_outputs/week6_1_closure_audit_results.json`) audits six methodological integrity questions on Week 6 without modifying any locked Week 0–6 historical benchmark outputs.

### 6.1 Audit 1 & 2 — Temporal Alignment of the Dormant Camera Filter & Full-Distribution Confidence Accounting

**Temporal alignment defect identified and corrected:** Original Week 6 predicted the dormant prior at re-entry time `t`, filtered it with `prev_est_cam` from `t_prev = t - 0.2 s`, and added `one_step_prop_var_m2 = 0.36 m²` on top of variance already propagated to `t` (both a 0.2 s timestamp mismatch and one-step B2 process-variance double-counting). Week 6.1 replaces this with `predict_dormant_for_reentry()` in `identity/dormant_state.py`:
1. Predict dormant `B2`/`B5` prior at `t_prev` using ONLY active teammates observed at `t_prev` (`prev_active_xy`).
2. Apply Week 5's non-recursive negative-observation likelihood using `prev_est_camera` at `t_prev` (exact timestamp alignment, zero future camera peek).
3. Propagate forward `t_prev → t` via exact incremental damped-CV displacement and exact incremental B2 variance `var_B2(age_t) - var_B2(age_prev)` (reproducing `B2(t)` to `< 1e-12` when `strength = 0`, zero double-counting).

**Top-5 truncation defect identified and corrected:** Original Week 6 stored only `top_candidates[:5]` on `AssociationDecisionRecord`, causing `metrics.py` to clip true dormant candidates ranked below 5th place to `1e-6` (`-log(1e-6) = 13.82 nats`) and omit tail mass from Brier. Week 6.1 retains the complete candidate distribution `all_candidate_probs` + `unknown_prob` (`max_prob_sum_err = 0.0`) and computes exact entity-grouped multi-class Brier and full-distribution NLL.

#### Full 10-Match Comparison (Week 6.1 Aligned + Full-Distribution vs. Legacy Alignment Diagnostic)

| Split & Variant (`ulp = -3.5, τ = 0.40`, 5% Noisy Team) | Correct ↑ | False ↓ | Precision ↑ | F1 ↑ | Full-Dist NLL ↓ | Full-Dist Brier ↓ | ECE ↓ | DS `B5+NE` MDE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DFL (`7`m):** `R5_w6_1_aligned_full_dist` *(corrected)* | `88.37%` | **`4.85%`** | **`94.74%`** | `91.44%` | **`0.5487`** | `0.1373` | `0.0208` | `4.065 m` |
| **DFL (`7`m):** `R5_legacy_w6_alignment_diag` *(old align, full dist)* | `88.64%` | `5.00%` | `94.61%` | `91.53%` | `0.5511` | `0.1366` | `0.0197` | `4.062 m` |
| **DFL (`7`m):** `R4_w6_1_aligned_full_dist` | `88.04%` | `4.74%` | `94.83%` | `91.30%` | `0.5205` | `0.1402` | `0.0243` | `4.071 m` |
| **Metrica (`3`m ZS):** `R5_w6_1_aligned_full_dist` *(corrected)* | **`91.55%`** | **`4.30%`** | **`95.46%`** | **`93.46%`** | **`0.4453`** | **`0.1085`** | `0.0193` | **`3.566 m`** |
| **Metrica (`3`m ZS):** `R5_legacy_w6_alignment_diag` *(old align, full dist)* | `91.45%` | `4.57%` | `95.18%` | `93.28%` | `0.4532` | `0.1106` | `0.0164` | `3.575 m` |
| **Metrica (`3`m ZS):** `R4_w6_1_aligned_full_dist` | `91.08%` | `4.16%` | `95.58%` | `93.27%` | `0.4376` | `0.1119` | `0.0226` | `3.569 m` |

- **Quantified top-5 truncation bias:**
  - **DFL (`7`m):** `875` true re-entries ranked `> 5th`, inflating Week 6's reported `R5` NLL by **`+0.1225 nats`** (`0.674` locked top-5 → **`0.5487 nats`** true full-distribution; Brier shift `-0.0045`).
  - **Metrica (`3`m):** `199` true re-entries ranked `> 5th`, inflating NLL by **`+0.0620 nats`** (`0.525` locked top-5 → **`0.4453 nats`** true full-distribution; Brier shift `-0.0032`).
  - **Level B (`15` SoccerNet clips):** `8` true re-entries ranked `> 5th`, inflating `R5_visual_app` NLL by **`+0.1951 nats`** (`1.6873 → 1.4921 nats`).

---

### 6.2 Audit 3 — R5 Global Bipartite Marginal Telemetry & Constraint Validation

Original Week 6's Sinkhorn fallback applied a final row normalization after column capping, violating the dormant-column capacity constraint $\sum_k P(I_j \mid T_k) \le 1$. Week 6.1 replaces it with log-domain **Williams & Lau (2014) bipartite partial-matching belief propagation** (`_williams_lau_bp_marginals`) for components $K_c > 6$, keeps ALL $M$ dormant edges without pruning for $K_c = 1$, and retains up to `10` edges/row for multi-tracklet components (`exact` 1-to-1 enumeration for $2 \le K_c \le 6$).

#### Real 10-Match Bipartite Telemetry (`R5_w6_1_aligned_full_dist`)

| Split | Total Rows (`K=1` Exact / `K=2..6` Exact / `K>6` BP) | Rows w/ `> 5` Viable Cands | Mean / Max Indep.-Row Pruned Mass Diag. | Max Row-Sum Err | Max Col-Cap Violation |
|---|---:|---:|---:|---:|---:|
| **DFL (`7` matches)** | `71,872` (`48,161` / `10,571` / **`16`** = `0.027%`) | `53,564` (`74.5%`) | `0.00248` / `0.443` | **`5.7 × 10⁻¹³`** | **`0.0`** |
| **Metrica (`3` matches)** | `31,855` (`21,673` / `4,588` / **`5`** = `0.019%`) | `19,950` (`62.6%`) | `0.00119` / `0.381` | **`5.2 × 10⁻¹³`** | **`0.0`** |

- **Synthetic Exact vs. Williams-Lau BP vs. Legacy Sinkhorn (`25` trials per regime):**
  - Legacy Sinkhorn violated dormant column capacity up to **`+0.166`** (`dense_5x4`, mean `+0.094`) and **`+0.083`** (`large_competing_10x7`, mean `+0.051`), with `0.102` mean error vs exact on `sparse_4x4`.
  - Williams-Lau BP achieved **`0.0`** column-capacity violation and `< 3.3 × 10⁻¹⁶` row-sum error on **every trial**, with `0.019` mean error vs exact on `sparse_4x4` (`100%` MAP argmax agreement), `0.016` on `dense_5x4` (`98.4%` MAP), and `0.051` on `dense_4x4` (`96.0%` MAP).
- **Pruning sensitivity (`DFL-MAT-J03WMX`):** Sweeping `(Δ=8, max_e=5)` → `(Δ=14, max_e=10)` → `(Δ=22, max_e=15)` keeps F1 virtually invariant (`92.64% → 92.69% → 92.69%`) while reducing mean pruned mass `20×` (`0.00414 → 0.00103 → 0.00021`) and reducing NLL (`0.5197 → 0.4921 → 0.4817 nats`). Components with edge pruning or BP ($K_c > 6$) are explicitly labeled approximate, never exact.

---

### 6.3 Audit 4 — Association-Score Structure & Component Ablation

`_score_candidate_loglik()` is explicitly classified as a **heuristic log-linear association score** (yielding empirically well-calibrated approximate posteriors after normalization), NOT a strictly factorized generative joint likelihood: the kinematic speed penalty shares displacement with the spatial Gaussian density, the age decay `-0.015 * dt` is a heuristic survival weight, and Level B cosine appearance is a heuristic log-odds term.

| Score Variant (`R5_w6_1`) | `J03WMX` F1 / False / NLL / Brier / ECE / DS MDE | `Metrica 3m ZS` F1 / False / NLL / Brier / ECE / DS MDE |
|---|---|---|
| **`full_heuristic_score`** | `92.69% / 4.83% / 0.4921 / 0.1190 / 0.0135 / 3.861 m` | `93.46% / 4.30% / 0.4453 / 0.1085 / 0.0193 / 3.566 m` |
| `no_kinematic_speed_penalty` | `92.56% / 5.05% / 0.5107 / 0.1208 / 0.0117 / 3.873 m` | `93.32% / 4.34% / 0.4506 / 0.1096 / 0.0187 / 3.565 m` |
| `no_age_hazard_penalty` | `91.71% / 4.50% / 0.5038 / 0.1321 / 0.0304 / 3.882 m` | `92.75% / 4.09% / 0.4455 / 0.1178 / 0.0362 / 3.584 m` |
| `pure_spatial_plus_team` | `91.73% / 4.52% / 0.5037 / 0.1319 / 0.0296 / 3.887 m` | `92.63% / 4.16% / 0.4519 / 0.1192 / 0.0362 / 3.584 m` |

- Removing the kinematic speed penalty causes negligible F1 change (`-0.13 pp`) and slightly improves ECE (`0.0135 → 0.0117`), confirming mild motion double-counting while the hard speed tail gate saves `-0.005 to -0.019 nats` on rare teleport tails.
- Removing the age hazard penalty noticeably degrades calibration (`ECE` nearly doubles `0.019 → 0.036` on Metrica!) and drops F1 by `-0.7 to -1.0 pp`, confirming that explicit absence-duration hazard weighting is necessary to prevent very old wide dormant tracks from dominating fresh exits.

---

### 6.4 Audit 5 — Controlled Metamorphic Permutation Invariance

Added `test_controlled_metamorphic_permutation_invariance_many_entities` (`12` entities, `6` per team, simultaneous `K = 3` and `K = 4` re-entries, fixed realization & seed, permuted persistent entity labels & column ordering), asserting bit-for-bit identical per-event decisions, assigned probabilities, unknown probabilities (`< 1e-10`), F1, NLL, and Brier (`< 1e-12`).

---

### 6.5 Audit 6 — Level B Real Broadcast 3-Fold Grouped Sequence-Level Cross-Validation

Splitting the 15 re-entry-rich SoccerNet GSR clips (selected by re-entry count, NOT randomly sampled) into **3 disjoint 5-clip folds** (`0` sequence overlap between training and held-out validation) and evaluating under full-distribution scoring exposes the exact appearance-weight vs. abstention trade-off:

| Level B Top-15 Held-Out Variant (Zero GT Team Labels, Annotated Boxes & Pitch Coords) | Correct ↑ | False ↓ | Abstained | Precision ↑ | F1 ↑ | Full-Dist NLL ↓ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R5_geom` *(geometry-only, full dist)* | `29.7%` | `3.1%` | `67.2%` | **`91.5%`** | `42.5%` | `1.4926` | `0.5319` | `0.096` |
| `R5_visual_app` *(default `β=10, τ=0.65`, full dist)* | `46.7%` | `7.0%` | `46.3%` | `85.5%` | `57.8%` | `1.4913` | `0.4460` | `0.115` |
| **`3-Fold CV (selected by train NLL, τ=0.65 → β=4.0, 3/3 folds)`** | `33.9%` | **`3.0%`** | `63.1%` | `89.5%` | `47.6%` | **`1.3596`** | `0.4874` | **`0.094`** |
| `3-Fold CV (selected by train F1 → β=14.0, τ=0.45, 3/3 folds)` | **`65.3%`** | `19.7%` | `15.0%` | `74.6%` | **`69.2%`** | `1.9688` | `0.4369` | `0.177` |

- Tuning by **train-only NLL** (`β = 4.0, τ = 0.65`, unanimous `3/3` folds) improves F1 (`+5.1 pp`), Brier (`-0.045`), AND full-distribution NLL (`-0.133 nats`) **with zero increase in false matches (`3.1% → 3.0%`)**!
- Tuning by **train-only F1** (`β = 14.0, τ = 0.45`, unanimous `3/3` folds) pushes held-out F1 to `69.2%` strictly by accepting much higher false matches (`19.7%`) and miscalibrated overconfident NLL (`1.969 nats`).

---

### 6.6 Final Closure Decision — Direct Answers to All Six Questions

1. **Is the dormant camera-filter propagation temporally consistent?** **Yes (now corrected and verified).** `predict_dormant_for_reentry()` predicts at `t_prev` using `t_prev` teammates, filters with `est_camera[t_prev]`, and propagates one exact incremental damped-CV step `t_prev → t` without double-counting B2 process variance or peeking at `est_camera[t]` (`test_reentry_temporal_alignment_no_double_counting_and_no_future_camera`).
2. **Are the reported association confidence metrics based on the complete candidate distribution?** **Yes (now corrected and verified).** `all_candidate_probs` + `unknown_prob` conserve probability mass (`max_prob_sum_err = 0.0`), removing the `+0.123 / +0.062 / +0.195 nat` top-5 truncation bias (`test_confidence_scoring_accounts_for_true_identity_ranked_below_fifth`).
3. **Does the R5 assignment approximation preserve its required mathematical constraints?** **Yes.** Replacing legacy Sinkhorn with log-domain Williams & Lau (2014) BP yields `max_row_sum_err <= 5.7 × 10⁻¹³` and `max_col_cap_violation = 0.0` across all `103,727` real Level A rows and `100/100` synthetic trials, with `99.97%` of real components solved by exact enumeration (`Kc <= 6`).
4. **Are the association probabilities genuinely calibrated or only heuristic score-normalized quantities?** **Empirically well-calibrated heuristic log-linear posteriors, NOT a strictly factorized generative joint likelihood.** Level A held-out `ECE` is `0.019–0.021` (strong empirical calibration), while Audit 4 shows mild motion overlap between Gaussian density and speed gating and reliance on the heuristic age-decay term.
5. **Does Level B establish appearance-based re-entry evidence under annotated-box conditions, without overclaiming live perception?** **Yes.** Grouped 3-fold sequence CV on 15 real 1080p SoccerNet GSR clips demonstrates real causal visual gains under annotated `bbox_image`/`bbox_pitch` (both calibrated `-0.133 nats` / `+5.1 pp` F1 at `3.0%` false rate and high-recall `69.2%` F1 at `19.7%` false rate), while explicitly noting non-random clip selection and zero live detection/homography.
6. **Is GoalX ready to move toward Level C perception development?** **Yes — Week 6 is scientifically closed.** The full-pitch probabilistic state, negative-evidence filtering, and identity-continuity layers are now mathematically aligned, non-leaky, properly scored, and validated across DFL, Metrica, and SoccerNet GSR. The decisive remaining bottleneck is **Level C raw broadcast perception**: live player detection, image-derived pitch homography with calibrated uncertainty and shot-cut gating, and visual team clustering / Re-ID from raw broadcast pixels.

---

### 6.7 Week 6.1.1 — R5 Candidate-Graph & Assignment Consistency Closure

This narrowly scoped final closure pass (`research/real_data/evaluation/week6_1_1_consistency_audit.py`, authoritative output `data/external/normalized/week6_outputs/week6_1_1_consistency_audit.json`) resolves a subtle candidate-graph mismatch in `R5` and cleans up showcase provenance metadata without touching any locked Week 0–6 historical JSONs.

#### Root Cause & Resolution
1. **Candidate-graph mismatch:** `_compute_jpda_bipartite_marginals()` pruned multi-tracklet ($K \ge 2$) edges to `active_mask` (`ll >= row_max - 14.0`, capped at `max_edges_per_row = 10`), setting `marg_match[~active_mask] = 0.0`, while `run_online_association_period()` still passed the **unpruned** `ll_mat` to `linear_sum_assignment()` and only filtered `marg_match >= tau_accept` *after* matching. Additionally, isolated `len(comp_k) == 1` rows within $K \ge 2$ events previously re-expanded to all $M$ columns rather than staying strictly on `active_edges[k]`.
2. **Two concrete failure modes:** (a) legacy unpruned Hungarian could select an edge pruned out of `active_mask` (guaranteed zero marginal, rejected); (b) legacy post-Hungarian thresholding could select and subsequently reject a low-marginal edge (`0 < marg_match < tau_accept`) whose dormant column blocked another tracklet with `marg_match >= tau_accept`.
3. **Unified fix (`_solve_r5_global_assignment` in `identity/association.py`):**
   - `_compute_jpda_bipartite_marginals()` now returns `active_mask` explicitly and evaluates isolated `len(comp_k) == 1` rows strictly over `active_edges[k]` (all $M$ edges when $K = 1$, zero cross-component column bleed when $K \ge 2$).
   - Global 1-to-1 Hungarian operates exclusively on the acceptable retained-edge graph `accept_mask = active_mask & (marg_match >= tau_accept) & (marg_match >= marg_unk[:, None])`, maximizing $\sum_{(k,j) \in M} (\text{marg}_{k,j} - \tau_{\text{accept}})$ against `0` for `I_unknown` abstention. By construction: every accepted edge lies in `active_mask`, satisfies `marg_match >= tau_accept` and `I_unknown` dominance, preserves global 1-to-1 matching, and cannot be blocked by pruned or sub-threshold edges (`0` pruned-edge or threshold violations across all evaluated datasets).

#### Confidence Accounting Clarifications
- **Complete retained-edge marginal distribution:** `all_candidate_probs` + `unknown_prob` represents the complete marginal distribution over all **retained** edges in `active_mask` (`max_prob_sum_err <= 5.7 × 10⁻¹³`, `max_col_cap_violation = 0.0`).
- **Candidate-edge pruning approximation:** Active only for $K \ge 2$ (`prune_delta_nats = 14.0`, `max_edges_per_row = 10`); $K = 1$ retains all $M$ dormant edges with zero pruning.
- **Williams-Lau BP approximation:** Used exclusively for connected components $K_c > 6$ (`16` DFL, `5` Metrica, `0` Level B components).
- **Independent-row softmax pruning-mass diagnostic:** `pruned_mass` (`independent_row_pruned_mass_per_row`) measures independent-row softmax tail mass dropped outside `active_edges[k]`; it is explicitly labeled as an **independent-row diagnostic**, NOT exact joint posterior pruned mass.

#### Observed Frequency of Affected Cases & Before/After Metrics (DFL, Metrica, Level B)

| Dataset & Config | Re-Entries (Birth Rows) | Legacy Pruned-Edge Selections | Legacy Rejected `< τ` (Zero / Pos) | Sub-Threshold Blocking (Events / Rows / Reassigned) | Eval-Only GT Predecessor Completely Pruned | Before (`Legacy`) → After (`Consistent`) F1 / Prec / Rec / NLL / Brier / ECE / DS MDE |
|---|---:|---:|---:|---:|---:|---|
| **DFL LOMO (`7`m, `ulp=-3.5, τ=0.40`)** | `71,768` (`71,872`) | **`1`** (`0.0014%`) | `4,692` (`1` / `4,691`) | `42` / `30` / `13` (`0.073%` events) | `211` (`0.294%`) | `91.44%→91.42%` / `94.73%→94.66%` / `88.37%→88.40%` / `0.5487→0.5489` / `0.1373→0.1371` / `0.0207→0.0202` / `4.066→4.065 m` |
| **Metrica ZS (`3`m, `ulp=-3.5, τ=0.40`)** | `31,808` (`31,855`) | **`0`** (`0.0%`) | `1,253` (`0` / `1,253`) | `25` / `16` / `9` (`0.097%` events) | `38` (`0.120%`) | `93.46%→93.42%` / `95.46%→95.41%` / `91.55%→91.51%` / `0.4455→0.4469` / `0.1085→0.1086` / `0.0193→0.0189` / `3.566→3.569 m` |
| **Level B `58` clips (Geom, `τ=0.65`)** | `774` (`1,010`) | **`0`** (`0.0%`) | `434` (`0` / `434`) | `0` / `0` / `0` | `6` (`0.775%`) | **Identical:** `52.24%` / `79.58%` / `42.27%` / `1.6213` / `0.4805` / `0.1297` |
| **Level B `15` clips (Visual App, `τ=0.65`)** | `343` (`416`) | **`0`** (`0.0%`) | `163` (`0` / `163`) | `0` / `0` / `0` | `4` (`1.166%`) | **Identical:** `57.81%` / `85.48%` / `46.69%` / `1.4913` / `0.4460` / `0.1152` |

#### Pruning Computational & Statistical Trade-Off (`DFL-MAT-J03WMX`, `10,499` Re-Entries)

| Pruning Regime (`R5_consistent`) | Wall Time | F1 ↑ | Precision ↑ | NLL ↓ | Brier ↓ | GT Completely Pruned | `K=2..exact_max_k` Exact / `BP` Comps |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`default_pruned_d14_m10` (`exact_max_k=6`)** | **`25.92 s`** | **`92.77%`** | `94.93%` | `0.4911` | **`0.1183`** | `15` (`0.14%`) | `1,458` / **`3`** |
| `relaxed_d25_m15_ex4` (`exact_max_k=4`) | `31.36 s` (`+21%`) | `92.76%` | `94.93%` | `0.4799` | `0.1185` | `1` (`0.01%`) | `1,536` / `12` |
| `unpruned_d1e6_m999_bp_ge4` (`exact_max_k=3`) | `34.73 s` (`+34%`) | `92.76%` | `94.93%` | `0.4815` | `0.1187` | `0` (`0.00%`) | `1,542` / `47` |

- Disabling pruning completely requires lowering `exact_max_k` from `6` to `3` to prevent $O(M^6)$ exact-DFS blowup (`15.7×` more BP approximations: `47` vs `3`), adds `+34%` runtime, yields zero F1 or Brier improvement (`92.76%` vs `92.77%`, `0.1187` vs `0.1183`), and recovers only `-0.0096 nats` from `15` (`0.14%`) extreme-tail GT predecessors. Retaining `(Δ = 14, max_edges = 10)` with a consistent candidate graph is therefore quantitatively justified.

#### Showcase Provenance Cleanup
- Replaced inaccurate `generator_revision` and placeholder `final_committed_asset_revision` in `reports/visualizations/week6/manifest.json` (and `build_week6_showcase.py`) with explicitly separated, reproducible identifiers:
  - `week6_benchmark_baseline_commit` (`cf5fed0a...`), `locked_week6_experiment_commit` (`414571e0...`), `week6_1_closure_audit_commit` (`bf10d9fe...`);
  - `generator_source`: exact SHA-256 + Git blob hashes (`git hash-object`) of `build_week6_showcase.py`, `pitch_theme.py`, and `week6_identity.json` (plus `base_head_at_generation` and `working_tree_dirty_at_generation`, never a misleading self-referential commit SHA);
  - `evaluation_result_sources`: per-file SHA-256 digests, `experiment_id`, producer script SHA-256, and producing commit/blob for all four Week 6 / 6.1 / 6.1.1 JSON outputs.
- Validated by 4 new deterministic regression tests in `test_week6_identity.py` (`15/15` passing) and updated provenance assertions in `test_showcase_visualizations.py`.
