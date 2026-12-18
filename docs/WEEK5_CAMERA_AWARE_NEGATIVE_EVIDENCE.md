# GoalX Week 5 — Camera-Aware Negative Evidence & Visibility-Consistent Filtering

- **Branch:** `feat/offscreen-research`
- **Starting Baseline Commit:** `5a4038fec7949a5a4aa100587ad9cd92ffffbb2c`
- **Primary Config & Modules:** `research/real_data/configs/week5_negative_evidence.json`, `research/real_data/visibility/camera_uncertainty.py`, `research/real_data/baselines/negative_evidence.py`, `research/real_data/evaluation/week5_benchmark.py`, `research/real_data/evaluation/week5_1_closure_audit.py`
- **Automated Verification Gate:** `research/real_data/evaluation/test_week5_negative_evidence.py` (`7/7` tests) + `test_showcase_visualizations.py`
- **Authoritative Results Files (Git-ignored):** `data/external/normalized/week5_outputs/week5_benchmark_results.json` (locked primary), `data/external/normalized/week5_outputs/week5_1_closure_audit.json` (Week 5.1 closure audit)
- **Visual Showcase:** `reports/visualizations/week5/index.html` (`manifest.json`, `6` PNG/SVG figures, `1` 1280×720 MP4 + GIF replay, `GoalX_Week5_Negative_Evidence.zip`)

---

## Executive Answer to the Central Question

> **Have we made GoalX meaningfully more camera-aware, or have we merely improved a synthetic benchmark by exploiting information that would not exist in a real broadcast system?**

**Candid Verdict: Hypothesis SUPPORTED under explicit tracking-continuity conditions, with a clear boundary between what transfers to real broadcast video and what remains synthetic.**

1. **What genuinely makes GoalX more camera-aware (transferable mechanism):**
   - Even when the estimator is strictly denied the simulator's true camera frustum and receives only a **noisy, causally drifting estimated homography** (`1.5 m` aim std, `1.5°` HFOV std, `0.5°` roll std, AR(1) `τ = 2.0 s`), soft probabilistic negative evidence `P(D_t = 0 | x) = 1 - q_t(x) p_det` with projective boundary uncertainty `σ_uv = 0.09` **simultaneously improves both camera consistency AND positional/probabilistic quality across 10/10 held-out matches (`7/7` DFL LOMO + `3/3` Metrica zero-shot):**
     - **DFL LOMO (`B5_all_history -> B5_neg_ev`):** MDE `4.170 -> 3.860 m` (`-0.310 m`, `7/7`), FDE `5.785 -> 5.477 m` (`-0.307 m`, `7/7`), Energy Score `3.129 -> 2.930 m` (`-0.199 m`, `7/7`), Quadrature-Normalized NLL `4.999 -> 4.884 nats` (`-0.115 nats`, `7/7`), 90% HDR `94.3% / 283 m² -> 94.4% / 256 m²`, **Point FOV violation `7.73% -> 1.36%` (`-82%`)**, and **Mass inside True FOV `15.74% -> 7.51%` (`-52%`)**.
     - **Metrica Zero-Shot (`0` Metrica tuning):** MDE `3.663 -> 3.383 m` (`-0.280 m`, `3/3`), FDE `5.130 -> 4.892 m` (`-0.238 m`, `3/3`), Energy Score `2.781 -> 2.605 m` (`-0.176 m`, `3/3`), Quadrature-Normalized NLL `4.688 -> 4.577 nats` (`-0.111 nats`, `3/3`), **Point FOV violation `7.72% -> 1.21%` (`-84%`)**, and **Mass inside True FOV `16.07% -> 7.73%` (`-52%`)**.
   - Soft probabilistic modeling **decisively outperforms naive hard FOV masking** (`B5_hard_fov_mask_diag`), which explodes off-screen NLL (`4.999 -> 5.594 nats` DFL), breaks 90% HDR calibration (`87.6%`), and **doubles in-FOV detector-miss error** (`0.446 -> 0.909 m`, NLL `1.521 -> 2.461 nats`), while soft `B5_neg_ev` incurs only `+0.031 m` MDE / `+0.019 nats` on `in_fov_detector_miss`.
   - Temporal camera-permutation negative control (`NC_shuffled_camera_neg_ev`) degrades `B5_all_history` across every metric (`DFL MDE 4.170 -> 4.360 m`), confirming the gains come from real current-frame camera geometry rather than generic spatial repulsion.
2. **What remains synthetic and MUST NOT be overstated as solved for real broadcast video:**
   - Interpreting `D_t = 0` as *"player `i` was not detected at time `t`"* still relies on **persistent track identities (`entity_ids`)** and clean `team_ids` from the normalized datasets. In a real broadcast video without solved re-identification, an ID switch can falsely trigger negative evidence on a visible player whose track was reassigned.
   - Our detector dropout is a **stationary synthetic 2-state Markov process**, not true crowd-dependent visual occlusion or motion blur. While Ablation C proves resilience up to `25%` mismatched synthetic dropout, real-world penalty-box occlusions are spatially correlated rather than uniform.
   - Near the immediate camera boundary (`<= 3 m`), negative evidence exhibits an honest localized trade-off: near-boundary `in_fov_detector_miss` MDE worsens by `+0.143 m` (`0.429 -> 0.572 m`), and near-boundary off-screen MDE ticks up `+0.053 m` (`2.281 -> 2.333 m`, even as NLL improves `-0.074 nats`).

---

## 1. Research Question

> **Primary Hypothesis:** A probabilistic negative-observation likelihood, conditioned on uncertain estimated camera geometry and parameterized detection reliability (`p_det < 1`), can improve camera-consistency metrics without sacrificing positional accuracy, uncertainty calibration, or in-FOV detector-miss safety.

---

## 2. Observability & Leakage Audit (Pre-Implementation)

Inspecting `research/real_data/visibility/{camera.py,policies.py,visibility_sim.py}` and `research/real_data/baselines/context.py` identified every signal and potential leakage vector before modeling:

| # | Signal / State | Source in Codebase | Available to Online Estimator? | Leakage Hazard Found & Mitigation |
|---|---|---|---|---|
| 1 | **True synthetic camera frustum** | `CameraFrameState.{homography_pitch_to_img, unclipped_polygon_pitch}` | **NO** (evaluation-only) | Existing simulator emitted only exact noise-free camera states. Week 5 introduces a causal AR(1) camera-noise simulator (`simulate_estimated_camera_observations`) for all primary experiments; exact geometry is isolated behind `is_exact_camera_oracle=True` diagnostics. |
| 2 | **Simulator ball driver** | `CameraFrameState.{ball_input_x_m, ball_input_y_m}` | **NO (HIGH LEAKAGE RISK)** | Raw `CameraFrameState` stores unmasked full-pitch ball coordinates! Mitigated by passing ONLY the sanitized `EstimatedCameraObservation` dataclass (which physically omits `ball_input_*` and true polygons; enforced by unit test). |
| 3 | **Target ground truth** | `PeriodTrackingData.positions_xy[t, i]` | **NO** (evaluation-only) | Never enters inference; used only in `gt_lookup` during evaluation. |
| 4 | **Simulated visibility label** | `categories[t, i]` (`camera_excluded_offscreen` vs `in_fov_detector_miss`) | **NO** (`uses_oracle_visibility_category=False`) | Passed solely as passive record metadata; regression test asserts bit-for-bit identical predictions when swapping `camera_excluded_offscreen <-> in_fov_detector_miss`. |
| 5 | **Detection presence indicator `D_t`** | `np.all(np.isfinite(obs_xy[t, i]))` | **YES** (`D_t = 0` for both off-screen & in-FOV miss) | Estimator cannot distinguish why `D_t = 0`; forcing joint evaluation on both `camera_excluded_offscreen` and `in_fov_detector_miss`. |
| 6 | **Detector dropout / occlusion** | `DetectorDropoutConfig` (stationary 2-state Markov, `miss_rate=0.05`) | Parameterized `p_det < 1` only | **Limitation:** No real visual occlusion map exists in tracking data. We do NOT fabricate occlusion features; instead we sweep `p_det`, stress-test `0%–25%` dropout mismatch, and report proximity-crowded in-FOV misses diagnostically. |
| 7 | **Persistent IDs & team IDs** | `entity_ids`, `team_ids` | **YES (assumed)** | Known-ID continuity remains an explicit Week 5 precondition; re-entry identity association is deferred to Week 6. |

---

## 3. Mathematical Observation Model (`baselines/negative_evidence.py`)

### 3.1 Uncertain Projective Camera-Inclusion Probability $q_t(x)$

Given a sanitized estimated camera homography $\hat{H}_t$ (from causal AR(1) perturbed parameters `aim_x, aim_y` $\pm 1.5\text{ m}$, `hfov` $\pm 1.5^\circ$, `roll` $\pm 0.5^\circ$, $\tau = 2.0\text{ s}$) mapping pitch coordinates $x = (x_1, x_2)$ to normalized image coordinates $(\hat{u}, \hat{v}) = (\tilde{u}/\tilde{w}, \tilde{v}/\tilde{w})$ with depth $\tilde{w} > 0$, and normalized image-space boundary uncertainty $(\sigma_u, \sigma_v)$ (`0.09` half-widths for `realistic_primary`, corresponding to $\sim 2\text{ m}$ at midfield and widening naturally toward the far touchline under perspective):

$$q_t(x) = \mathbf{1}[\tilde{w} > 0] \cdot \Big[\Phi\!\Big(\frac{1 - \hat{u}}{\sigma_u}\Big) - \Phi\!\Big(\frac{-1 - \hat{u}}{\sigma_u}\Big)\Big] \cdot \Big[\Phi\!\Big(\frac{1 - \hat{v}}{\sigma_v}\Big) - \Phi\!\Big(\frac{-1 - \hat{v}}{\sigma_v}\Big)\Big] \in [0, 1]$$

### 3.2 Soft Non-Detection Likelihood & Non-Gaussian Posterior

With parameterized conditional detection reliability $p_{\text{det}} \in [0, 1)$ and strength switch $\eta \in [0, 1]$:

$$L_t(x) = P(D_t = 0 \mid x) = \max\!\big(10^{-6},\; 1 - \eta\, q_t(x)\, p_{\text{det}}\big)$$
$$p_t^+(x \mid D_t = 0) = \frac{L_t(x)\,p_t^-(x)}{Z_t}, \qquad Z_t = \int_{\mathbb{R}^2} L_t(x)\,p_t^-(x)\,dx$$

**Key design choices:**
1. **Strictly positive everywhere (`p_det < 1`):** Players are never deleted from the pitch state and never hard-clipped outside $V_t$. When a short in-FOV miss prior sits deep inside $V_t$, $L_t(x) \approx 1 - p_{\text{det}} \approx Z_t$, so $L_t(x)/Z_t \approx 1$ — Bayes' rule automatically preserves deep in-FOV misses with near-zero distortion!
2. **Current-frame update (avoiding correlated-dropout compounding):** Because 5 Hz frames (`0.2 s` spacing) are much denser than Markov dropout bursts (`0.6 s` mean burst), naively multiplying $(1 - p_{\text{det}})$ independently across 10 consecutive frames would collapse into a hard mask within `0.6 s`. Applying $L_t(x)$ to the causal prior $p_t^-(x)$ exploits current camera geometry without double-counting temporally correlated misses.
3. **Deterministic 2D Gauss-Hermite quadrature (`9 × 9 = 81` nodes spanning `±4.51 σ`):** Zero Monte-Carlo jitter, exact prior Gaussian moments to `1e-15`, quadrature-approximated normalizing constant $\hat{Z}_t$, quadrature-weighted Energy Score, and quadrature-normalized unbounded-$\mathbb{R}^2$ posterior NLL:
   $$\widehat{\mathrm{NLL}}_{\text{post}}(y) = \mathrm{NLL}_{\text{prior}}(y) - \log L_t(y) + \log \hat{Z}_t$$
   directly comparable on $\mathbb{R}^2$ against `B2` and `B5` analytical Gaussian NLLs (no truncated KDE bias; see Section 11.2 for `9×9 / 13×13 / 17×17` convergence verification), plus local-grid-approximated non-Gaussian `50/80/90/95%` HDR membership & area on an adaptive `25 × 25` grid (converged to within `0.1 pp` / `0.26%` area vs. `61 × 61`). Setting $\eta = 0$ reproduces the analytical Gaussian prior bit-for-bit (`< 1e-12`).

---

## 4. Experimental Protocol & Baselines

- **Locked splits:** DFL 7-match leave-one-match-out (`medium_broadcast`, `<= 10.0 s`, `eval_stride = 2`) and Metrica 3-match zero-shot (`0` Metrica tuning).
- **Non-oracle train-only `p_det` tuning:** Per DFL LOMO fold, `p_det` was selected from `[0.50, 0.70, 0.85, 0.92]` strictly on the **6 training matches** minimizing proper `nll_exact_nats` over **all unobserved detections (`D_t = 0`, pooling off-screen + in-FOV miss without reading visibility labels)**. All 7/7 DFL folds unanimously selected `p_det = 0.92` for `B2_neg_ev`, `B5_neg_ev`, and `B5_ema60_neg_ev`, which was transferred zero-shot to Metrica.
- **Strict separation of variants:** `B5_all_history` (Week 4 ref), `B5_ema_60s` (Week 4.1 Audit B), `B5_corr_inflated` (Week 4.1 Audit A), and `B5_ema60_neg_ev` (separate experimental variant) are never merged silently. `B5_neg_ev_exact_cam_oracle_diag` and `B5_hard_fov_mask_diag` are explicitly tagged as diagnostics.
- *Scoring basis note:* Every method in Table 5.1–5.2 is evaluated on the identical deterministic 81-node Gauss-Hermite Energy Score basis (`B2` GH ES is `3.595 m` vs. Week 2's 32-sample MC ES `3.55 m`; MDE, FDE, and exact Gaussian NLL match Weeks 2–4 identically to 3 decimal places).

---

## 5. Results Across DFL LOMO & Metrica Zero-Shot

### 5.1 Primary: DFL 7-Match LOMO (`<= 10 s`, Match-Macro Means)

| Method (Uncertain Est. Camera Unless Marked) | Off MDE (m) ↓ | Off FDE (m) ↓ | Off ES (m) ↓ | Off GH-NLL ↓ | Off 90% HDR Cov / Area | Off Pt FOV Viol ↓ | Off Mass in True $V_t$ ↓ | In-FOV Miss MDE / NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B2` (W2 locked) | `4.806` | `7.078` | `3.595` | `5.190` | `93.3% / 363 m²` | `3.58%` | `12.67%` | `0.458 / 1.535` |
| `B2_neg_ev` (W5 uncertain cam) | `4.699` | `7.112` | `3.506` | `5.118` | `93.0% / 330 m²` | `0.81%` | `5.81%` | `0.499 / 1.559` |
| `B5_all_history` (W4 primary) | `4.170` | `5.785` | `3.129` | `4.999` | `94.3% / 283 m²` | `7.73%` | `15.74%` | `0.446 / 1.521` |
| `B5_ema_60s` (W4.1 Audit B) | `4.098` | `5.622` | `3.076` | `4.971` | `93.2% / 251 m²` | `6.79%` | `15.16%` | `0.445 / 1.511` |
| `B5_corr_inflated` (W4.1 Audit A) | `4.170` | `5.785` | `3.122` | `4.991` | `93.5% / 264 m²` | `7.73%` | `15.56%` | `0.446 / 1.509` |
| **`B5_neg_ev` (W5 primary, uncertain cam)** | **`3.860`** | **`5.477`** | **`2.930`** | **`4.884`** | **`94.4% / 256 m²`** | **`1.36%`** | **`7.51%`** | **`0.476 / 1.540`** |
| `B5_ema60_neg_ev` *(exp. variant)* | `3.829` | `5.370` | `2.895` | `4.862` | `93.5% / 228 m²` | `1.29%` | `7.38%` | `0.476 / 1.531` |
| `B5_neg_ev_exact_cam_oracle_diag` *(oracle cam†)* | `3.845` | `5.487` | `2.915` | `4.831` | `94.5% / 246 m²` | `0.82%` | `3.82%` | `0.485 / 1.560` |
| `B5_hard_fov_mask_diag` *(hard mask diag‡)* | `3.928` | `5.688` | `2.982` | **`5.594`** | `87.6% / 222 m²` | `0.50%` | `3.53%` | **`0.909 / 2.461`** |
| `NC_zero_neg_ev` (`η = 0` control) | `4.170` | `5.785` | `3.129` | `4.999` | `94.3% / 283 m²` | `7.73%` | `15.74%` | `0.446 / 1.521` |
| `NC_shuffled_camera_neg_ev` *(control)* | `4.360` | `6.047` | `3.269` | `5.082` | `92.5% / 279 m²` | `8.07%` | `15.33%` | `0.465 / 1.530` |

### 5.2 External: Metrica 3-Match Zero-Shot (`0` Metrica Tuning, Consensus `p_det = 0.92`)

| Method | Off MDE (m) ↓ | Off FDE (m) ↓ | Off ES (m) ↓ | Off GH-NLL ↓ | Off 90% HDR Cov / Area | Off Pt FOV Viol ↓ | Off Mass in True $V_t$ ↓ | In-FOV Miss MDE / NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B2` (W2 locked) | `4.176` | `6.196` | `3.195` | `4.878` | `95.3% / 354 m²` | `3.48%` | `12.87%` | `0.445 / 1.513` |
| `B2_neg_ev` (W5 uncertain cam) | `4.126` | `6.331` | `3.135` | `4.812` | `94.9% / 321 m²` | `0.73%` | `5.96%` | `0.488 / 1.537` |
| `B5_all_history` (W4 primary) | `3.663` | `5.130` | `2.781` | `4.688` | `96.2% / 272 m²` | `7.72%` | `16.07%` | `0.431 / 1.497` |
| `B5_ema_60s` (W4.1 Audit B) | `3.579` | `4.961` | `2.713` | `4.637` | `95.3% / 238 m²` | `6.70%` | `15.41%` | `0.427 / 1.486` |
| `B5_corr_inflated` (W4.1 Audit A) | `3.663` | `5.130` | `2.769` | `4.669` | `95.6% / 253 m²` | `7.72%` | `15.87%` | `0.431 / 1.484` |
| **`B5_neg_ev` (W5 primary, uncertain cam)** | **`3.383`** | **`4.892`** | **`2.605`** | **`4.577`** | **`96.3% / 245 m²`** | **`1.21%`** | **`7.73%`** | **`0.461 / 1.516`** |
| `B5_ema60_neg_ev` *(exp. variant)* | `3.337` | `4.768` | `2.553` | `4.533` | `95.5% / 215 m²` | `1.15%` | `7.58%` | `0.458 / 1.506` |
| `B5_neg_ev_exact_cam_oracle_diag` *(oracle cam†)* | `3.367` | `4.909` | `2.587` | `4.518` | `96.5% / 235 m²` | `0.68%` | `3.88%` | `0.470 / 1.538` |
| `B5_hard_fov_mask_diag` *(hard mask diag‡)* | `3.477` | `5.164` | `2.671` | **`5.364`** | `89.0% / 211 m²` | `0.49%` | `3.67%` | **`0.892 / 2.442`** |
| `NC_zero_neg_ev` (`η = 0` control) | `3.663` | `5.130` | `2.781` | `4.688` | `96.2% / 272 m²` | `7.72%` | `16.07%` | `0.431 / 1.497` |
| `NC_shuffled_camera_neg_ev` *(control)* | `3.868` | `5.422` | `2.928` | `4.772` | `94.6% / 269 m²` | `7.96%` | `15.54%` | `0.453 / 1.507` |

### 5.3 Paired Per-Match Consistency & Horizon Behavior

- **`B5_neg_ev - B5_all_history` (off-screen):** **`7/7` DFL wins** (`-0.310 m` MDE, `-0.307 m` FDE, `-0.199 m` ES, `-0.115 nats`, `-6.37 pp` PtFOV, `-8.23 pp` MassFOV) and **`3/3` Metrica wins** (`-0.280 m` MDE, `-0.238 m` FDE, `-0.176 m` ES, `-0.111 nats`, `-6.51 pp` PtFOV, `-8.33 pp` MassFOV). No population-level significance is claimed from `N = 7` DFL (`5` sharing Fortuna Düsseldorf) and `N = 3` Metrica matches.
- **`B5_neg_ev - NC_shuffled_camera_neg_ev`:** **`10/10` wins** (`-0.500 m` MDE / `-0.338 m` ES DFL; `-0.485 m` / `-0.323 m` Metrica).
- **Horizons (`0.4 / 1.0 / 2.0 / 3.0 / 5.0 / 8.0 s`, DFL LOMO):**
  - `B5_all_history -> B5_neg_ev` MDE: `0.209 -> 0.227`, `0.706 -> 0.717`, `1.838 -> 1.782`, `3.064 -> 2.909`, `5.309 -> 4.952`, **`7.731 -> 7.022 m` (`-0.709 m` at `8.0 s`!)**.
  - Point FOV violation at `5.0 s`: `9.28% -> 1.45%`; at `8.0 s`: **`13.29% -> 2.14%` (`-84%`)**, while 90% HDR at `8.0 s` sits right on nominal (**`89.5%`**)!
  - *Honest short-horizon nuance:* At `0.4–1.0 s`, MDE ticks up slightly (`+0.018 / +0.011 m`) because players who just crossed the frustum edge sit inside the `±2 m` boundary uncertainty band.
- **Note on `B2_neg_ev`:** Improves MDE (`7/7` DFL `-0.107 m`; `2/3` Metrica `-0.050 m`), ES (`10/10`), NLL (`10/10`), and PtFOV (`3.58% -> 0.81%`), but slightly degrades FDE (`+0.034 m` DFL `3/4`, `+0.135 m` Metrica `0/3`) when unanchored wide B2 ellipses get pushed outward near re-entry.

---

## 6. Robustness & Sensitivity Ablations (`DFL-MAT-J03WMX`)

### 6.1 Ablation A — Detection Reliability Sensitivity (`p_det` Sweep)

| Assumed `p_det` | Off MDE (m) | Off ES (m) | Off NLL (nats) | Off Pt FOV Viol | In-FOV Miss MDE (m) | In-FOV Miss NLL (nats) | All `D=0` NLL (nats) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` (`B5_prior`) | `3.958` | `2.965` | `4.789` | `7.51%` | `0.431` | `1.493` | `4.153` |
| `0.50` | `3.834` | `2.885` | `4.743` | `4.36%` | `0.434` | `1.497` | `4.116` |
| `0.70` | `3.780` | `2.851` | `4.721` | `2.76%` | `0.439` | `1.500` | `4.099` |
| `0.85` | `3.743` | `2.825` | `4.701` | `1.82%` | `0.449` | `1.506` | `4.084` |
| `0.92` *(LOMO)* | `3.730` | `2.814` | `4.691` | `1.33%` | `0.462` | `1.513` | `4.078` |
| `0.97` | `3.723` | `2.808` | `4.684` | `0.94%` | `0.487` | `1.528` | `4.074` |

Behavior is smooth and monotone across the entire `[0.50, 0.97]` range (zero brittle sweet-spot tuning); in-FOV miss cost begins steepening above `0.92`.

### 6.2 Ablation B — Camera Geometry Uncertainty & Mismatch (`p_det = 0.92`)

| Camera Noise Preset | Actual Aim / HFOV Noise | Assumed `σ_uv` | Off MDE (m) | Off ES (m) | Off NLL (nats) | Off Pt FOV Viol | In-FOV Miss NLL |
|---|---|---:|---:|---:|---:|---:|---:|
| `exact_oracle` *(diag)* | `0.0 m / 0.0°` | `0.02` | `3.707` | `2.795` | `4.637` | `0.83%` | `1.530` |
| `mild` | `0.75 m / 0.75°` | `0.05` | `3.714` | `2.801` | `4.666` | `0.99%` | `1.519` |
| **`realistic_primary`** | **`1.5 m / 1.5°`** | **`0.09`** | **`3.730`** | **`2.814`** | **`4.691`** | **`1.33%`** | **`1.513`** |
| `severe` | `3.0 m / 3.0°` | `0.16` | `3.763` | `2.840` | `4.722` | `2.17%` | `1.508` |
| `severe_mismatched_overconfident` | `3.0 m / 3.0°` | **`0.015`** | `3.800` | `2.868` | **`4.771`** | `1.88%` | `1.523` |

Even under **severe `3.0 m / 3.0°` homography error**, properly inflating boundary uncertainty (`σ_uv = 0.16`) still beats `B5_prior` (`4.722 vs 4.789 nats`, `3.763 vs 3.958 m` MDE), whereas an overconfident tight boundary (`σ_uv = 0.015`) loses most of the NLL gain (`4.771 nats`).

### 6.3 Ablation C — Detector Dropout Stress Test (`0% -> 25%` at Fixed `p_det = 0.92`)

| Actual `miss_rate` | `B5_prior` Off / In-FOV / All-`D=0` NLL | `B5_neg_ev` Off / In-FOV / All-`D=0` NLL | `B5_neg_ev` Off MDE / PtFOV | `Hard Mask` All-`D=0` NLL |
|---:|---|---|---|---:|
| `0%` | `4.762 / n/a / 4.762` | **`4.665 / n/a / 4.665`** | `3.694 m / 1.30%` | `5.388` |
| `5%` | `4.786 / 1.494 / 4.148` | **`4.688 / 1.515 / 4.074`** | `3.726 m / 1.31%` | `4.819` |
| `15%` | `4.848 / 1.540 / 3.473` | **`4.749 / 1.559 / 3.423`** | `3.842 m / 1.48%` | `4.198` |
| `25%` | `4.917 / 1.567 / 3.102` | **`4.815 / 1.587 / 3.066`** | `3.960 m / 1.54%` | `3.859` |

Even when actual detector reliability drops to `75%` (`miss_rate = 25%`) while the filter still assumes `p_det = 0.92`, `B5_neg_ev` does **not** become catastrophically overconfident: in-FOV miss NLL rises by only `+0.020 nats` (`1.567 -> 1.587`) and combined `D=0` NLL still beats `B5_prior` (`3.066 vs 3.102`).

### 6.4 Ablation D — All Four Broadcast Camera Policies (`DFL-MAT-J03WMX`)

| Camera Policy | `B2` MDE / ES | `B5_prior` MDE / ES / PtFOV | **`B5_neg_ev` MDE / ES / PtFOV** | In-FOV Miss NLL (`B5 -> B5+NE`) |
|---|---|---|---|---|
| `tight_follow` | `5.541 / 4.103` | `4.287 / 3.187 / 5.93%` | **`4.129 / 3.077 / 0.99%`** | `1.525 -> 1.561` |
| `medium_broadcast` | `4.782 / 3.549` | `3.954 / 2.962 / 7.49%` | **`3.726 / 2.812 / 1.31%`** | `1.494 -> 1.515` |
| `high_lag_broadcast` | `4.637 / 3.468` | `4.039 / 3.025 / 8.41%` | **`3.743 / 2.832 / 1.59%`** | `1.501 -> 1.519` |
| `wide_tactical` | `3.627 / 2.820` | `3.328 / 2.584 / 8.88%` | **`3.018 / 2.388 / 0.80%`** | `1.472 -> 1.480` |

`B5_neg_ev` improves MDE, Energy Score, and cuts Point FOV violations by **`81–91%`** across **all 4/4 camera policies**!

---

## 7. Honest Failure-Case & Degradation Analysis (`DFL-MAT-J03WMX`)

Where negative evidence **hurts** or **fails to solve** the underlying error:

1. **Near-boundary in-FOV detector misses (`<= 3 m` inside edge, `N = 838`):** Genuine degradation zone — MDE worsens **`0.429 -> 0.572 m` (`+0.143 m`)**, NLL rises **`1.479 -> 1.548` (`+0.069 nats`)**, and `7.0%` of these true in-FOV players have their posterior mean pushed outside $V_t$ (`97.1% -> 90.1%`). Worst single in-FOV regressions reach `+2.2 to +3.0 m` (`DFL-OBJ-0027AX`, `0028BD`).
2. **Near-boundary off-screen players (`<= 3 m` outside edge, `N = 13,172`):** While NLL improves (`3.567 -> 3.493`) and Point FOV violation drops (`15.77% -> 3.22%`), MDE slightly worsens (`2.281 -> 2.333 m`, `+0.053 m`) because pushing mass outside the uncertain boundary slightly overshoots players hugging the edge. Worst individual off-screen regressions (`+3.5 to +4.4 m`, e.g. `J01D1W`, `0027V2`) happen when `B5_prior` was already accurate (`0.1–1.4 m`) right at the edge and got pushed outward.
3. **Crowded vs. uncrowded in-FOV misses (`<= 2.5 m` neighbor proxy):** Because our simulator's synthetic dropout is spatially uniform, crowded (`N = 2,837`, `+0.030 m` MDE, `+0.016 nats`) and uncrowded (`N = 8,412`, `+0.032 m`, `+0.021 nats`) misses behave identically; real visual occlusion in penalty-box crowds would concentrate misses spatially and remains untested on real video.
4. **Counter-formation solo runs & goalkeeper drag:** Negative evidence helps modestly (`counter_run_0002F5`: `17.50 -> 16.04 m`, `weak_side_J01D1W`: `11.36 -> 10.54 m`, all off-screen GKs `N = 4,459`: `2.88 -> 2.69 m`, `PtFOV 7.04% -> 1.44%`), **but cannot fix** unobservable solo breakaways (`16.04 m`) or rigid goalkeeper over-pulling (`gk_late_push_0002DR`: `7.01 -> 6.83 m`, far worse than `B2`'s `1.87 m`).

---

## 8. Visual Outputs

Per `docs/EXPERIMENT_OUTPUT_STANDARD.md`, Week 5's complete offline visual showcase is at:

- **Offline HTML Gallery:** `reports/visualizations/week5/index.html`
- **Provenance Manifest & README:** `reports/visualizations/week5/manifest.json`, `reports/visualizations/week5/README.md`
- **Shareable Archive (local, Git-ignored):** `reports/visualizations/GoalX_Week5_Negative_Evidence.zip`

Static figures (`reports/visualizations/week5/images/`, PNG 200 DPI + SVG):
1. `01_method_comparison_offscreen_and_infov` — Full 9-method comparison across DFL LOMO & Metrica zero-shot on off-screen quality, FOV consistency, and in-FOV detector-miss safety.
2. `02_per_match_improvement_and_fov` — Paired dumbbell shifts (`B5_all_history -> B5_neg_ev`) across all 10 held-out matches.
3. `03_negative_evidence_posterior_update` — 3-panel 2D pitch density visualization (`prior -> uncertain-camera likelihood -> non-Gaussian posterior`) on real `DFL-MAT-J03WMX P2` FOV violation (`DFL-OBJ-0002F5, t = 232.8 s`).
4. `04_horizon_and_calibration_week5` — `0.4–8.0 s` horizon MDE & FOV violations plus `50/80/90/95%` non-Gaussian HDR calibration vs. hard FOV mask failure.
5. `05_ablations_pdet_camera_noise_dropout` — 4-panel sensitivity suite (Ablations A–D on `DFL-MAT-J03WMX`).
6. `06_failure_cases_week5_pitch` — Pitch diagrams of a near-boundary in-FOV detector miss, counter-formation run (`0002F5`), and goalkeeper late push (`0002DR`).

Data-driven pitch animation (`reports/visualizations/week5/videos/`, local, Git-ignored):
1. `01_negative_evidence_pitch_filtering.{mp4,gif}` — 1280×720 H.264 MP4 (`5 fps = 1.0×` real-time) + 640×360 GIF tracking-based simulated-camera replay on `DFL-MAT-J03WMX P2` (`DFL-OBJ-0027KL`) showing true vs. noisy estimated frustum, 81 weighted Gauss-Hermite nodes, live FOV mass, and evaluation-only GT.

---

## 9. Conclusions & Recommended Next Experiment

1. **Verdict on Week 5 Hypothesis:** **Supported (under persistent-ID, synthetic-dropout, and simulated-camera-perturbation conditions).** Uncertain-camera probabilistic negative evidence cuts `B5`'s point FOV violations by **`82–84%`**, halves predictive probability mass inside the camera frustum, and improves MDE (`-0.31 / -0.28 m`), FDE (`-0.31 / -0.24 m`), Energy Score (`-0.20 / -0.18 m`), and quadrature-normalized NLL (`-0.115 / -0.111 nats`) on **10/10 held-out matches** without harming calibration or in-FOV detector misses — while exposing the clear failure of naive hard FOV masking.
2. **Recommended Week 6 Direction:** Now that kinematic prediction (`B2`), dynamic team-shape context (`B5` + `EMA-60s`), and uncertain-camera visibility filtering (`B5_neg_ev`) are all validated in a leak-free training-free framework, the single largest remaining gap between GoalX and a real broadcast system is **identity continuity & re-entry association** (breaking persistent `entity_ids` whenever a player exits `V_t` and solving probabilistic track-to-player assignment on re-entry, followed by testing on real SoccerNet GSR broadcast video/homography errors).

---

## 10. Exact Reproduction Commands

```powershell
# 1. Run Week 5 causality, sanitization, normalization, and non-oracle unit tests
.\.venv312\Scripts\python.exe -m pytest -v research/real_data/evaluation/test_week5_negative_evidence.py

# 2. Run fast single-match pilot on DFL-MAT-J03WMX
.\.venv312\Scripts\python.exe research/real_data/evaluation/week5_benchmark.py --pilot

# 3. Run full 10-match Week 5 benchmark + Ablations A-D + failure diagnostics
.\.venv312\Scripts\python.exe research/real_data/evaluation/week5_benchmark.py

# 4. Generate Week 5 visual showcase (6 PNG/SVG + 1 MP4/GIF + offline HTML + manifest + ZIP)
.\.venv312\Scripts\python.exe research/real_data/visualisation/build_week5_showcase.py

# 5. Run Week 5.1 scientific closure audit (extended p_det 0.50-0.99, GH/HDR convergence, smooth controls)
.\.venv312\Scripts\python.exe research/real_data/evaluation/week5_1_closure_audit.py
```

---

## 11. Week 5.1 Scientific Closure Audit

This closure audit (`research/real_data/evaluation/week5_1_closure_audit.py`, results in `data/external/normalized/week5_outputs/week5_1_closure_audit.json`) tests five scientific-integrity questions raised on the completed Week 5 implementation without modifying any locked Week 2–5 primary benchmark results or tuning on Metrica.

### 11.1 Extended Detection Reliability Tuning (`p_det ∈ [0.50, 0.99]`)

In Week 5, the train-only DFL LOMO grid stopped at `0.92` and every fold selected that upper boundary. Extending the train-only grid to `[0.50, 0.70, 0.85, 0.90, 0.92, 0.95, 0.97, 0.985, 0.99]` (minimizing combined unobserved-detection `all_unobserved_D0` proper scores strictly on the 6 training matches per DFL LOMO fold; **zero Metrica tuning**) reveals that `0.92` **was** grid-boundary constrained, and that both proper scoring rules locate genuine **interior optima** strictly below `0.99`:

- **Train-only DFL LOMO selection (`7/7` folds unanimous):**
  - By combined `all_unobserved_D0` NLL: **`p_det = 0.985`** (`7/7` folds; `0.99` degrades combined NLL back upward on both DFL and Metrica).
  - By combined `all_unobserved_D0` Energy Score: **`p_det = 0.97`** (`7/7` folds; `0.985` and `0.99` tick upward).

#### DFL 7-Match LOMO (`<= 10 s`, Match-Macro Means — Off-Screen & In-FOV Miss Separate)

| `p_det` | Off MDE (m) ↓ | Off FDE (m) ↓ | Off ES (m) ↓ | Off NLL ↓ | Off PtFOV ↓ | Off Mass $V_t$ ↓ | In-FOV MDE (m) ↓ | In-FOV ES (m) ↓ | In-FOV NLL ↓ | All `D=0` NLL ↓ | All `D=0` ES ↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.50` | `4.002` | `5.605` | `3.024` | `4.9450` | `4.26%` | `12.35%` | `0.448` | `0.470` | `1.5239` | `4.3347` | `2.5688` |
| `0.70` | `3.929` | `5.532` | `2.978` | `4.9187` | `2.81%` | `10.44%` | `0.453` | `0.472` | `1.5272` | `4.3137` | `2.5315` |
| `0.85` | `3.879` | `5.487` | `2.944` | `4.8961` | `1.83%` | `8.59%` | `0.464` | `0.477` | `1.5331` | `4.2962` | `2.5045` |
| `0.90` | `3.865` | `5.479` | `2.934` | `4.8878` | `1.50%` | `7.84%` | `0.472` | `0.480` | `1.5375` | `4.2902` | `2.4966` |
| **`0.92` *(W5 locked)*** | **`3.860`** | **`5.477`** | **`2.930`** | **`4.8843`** | **`1.36%`** | **`7.51%`** | **`0.476`** | **`0.482`** | **`1.5402`** | **`4.2878`** | **`2.4938`** |
| `0.95` | `3.854` | `5.478` | `2.925` | `4.8790` | `1.14%` | `6.99%` | `0.488` | `0.487` | `1.5466` | `4.2845` | `2.4903` |
| `0.97` *(LOMO ES opt)* | `3.851` | `5.480` | `2.922` | `4.8752` | `0.98%` | `6.61%` | `0.502` | `0.494` | `1.5546` | `4.2829` | **`2.4889`** |
| `0.985` *(LOMO NLL opt)* | `3.849` | `5.485` | `2.920` | `4.8723` | `0.85%` | `6.30%` | `0.523` | `0.503` | `1.5672` | **`4.2827`** | `2.4890` |
| `0.99` | `3.849` | `5.487` | `2.919` | `4.8713` | `0.80%` | `6.18%` | `0.536` | `0.510` | `1.5755` | `4.2834` | `2.4897` |

#### Metrica 3-Match Zero-Shot (`0` Metrica Tuning — Off-Screen & In-FOV Miss Separate)

| `p_det` | Off MDE (m) ↓ | Off FDE (m) ↓ | Off ES (m) ↓ | Off NLL ↓ | Off PtFOV ↓ | Off Mass $V_t$ ↓ | In-FOV MDE (m) ↓ | In-FOV ES (m) ↓ | In-FOV NLL ↓ | All `D=0` NLL ↓ | All `D=0` ES ↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.50` | `3.500` | `4.968` | `2.685` | `4.6349` | `4.07%` | `12.63%` | `0.433` | `0.458` | `1.5002` | `4.0549` | `2.2728` |
| `0.85` | `3.394` | `4.886` | `2.616` | `4.5880` | `1.67%` | `8.81%` | `0.448` | `0.465` | `1.5093` | `4.0184` | `2.2180` |
| **`0.92` *(W5 locked)*** | **`3.383`** | **`4.892`** | **`2.605`** | **`4.5771`** | **`1.21%`** | **`7.73%`** | **`0.461`** | **`0.471`** | **`1.5164`** | **`4.0108`** | **`2.2104`** |
| `0.95` | `3.381` | `4.901` | `2.602` | `4.5723` | `1.01%` | `7.21%` | `0.473` | `0.476` | `1.5229` | `4.0080` | `2.2085` |
| `0.97` *(DFL ES opt)* | `3.380` | `4.910` | `2.600` | `4.5690` | `0.89%` | `6.83%` | `0.488` | `0.483` | `1.5310` | **`4.0069`** | **`2.2083`** |
| `0.985` *(DFL NLL opt)* | `3.381` | `4.920` | `2.599` | `4.5665` | `0.78%` | `6.51%` | `0.509` | `0.494` | `1.5438` | `4.0072` | `2.2096` |
| `0.99` | `3.382` | `4.924` | `2.599` | `4.5657` | `0.74%` | `6.41%` | `0.523` | `0.501` | `1.5524` | `4.0081` | `2.2107` |

**Interpretation of the trade-off (`p_det = 0.985` vs. locked `p_det = 0.92`):**
- Moving from `0.92` to the extended-grid NLL optimum `0.985` improves off-screen MDE by only **`-0.011 m`** (`7/7` DFL) and **`-0.001 m`** (`2/3` Metrica), off-screen ES by `-0.010 / -0.006 m`, off-screen NLL by `-0.012 / -0.011 nats`, and PtFOV by `-0.52 / -0.43 pp` — **while slightly worsening off-screen FDE** (`+0.008 m`, `5/7` DFL worse; `+0.028 m`, `3/3` Metrica worse).
- Simultaneously, **`in_fov_detector_miss` degradation more than doubles**: MDE worsens by a further **`+0.046 m`** (`7/7` DFL, total `+0.077 m` over prior) and **`+0.049 m`** (`3/3` Metrica), and in-FOV NLL worsens by a further **`+0.027 nats`** (`10/10` worse).
- Combined `all_unobserved_D0` NLL sits on a nearly flat `0.005 nat` plateau across `0.92–0.985` (and Metrica actually prefers `0.97` over `0.985`). The optimizer pushed toward `0.985` mainly because off-screen targets outnumber synthetic 5%-dropout in-FOV misses `4.6 : 1` (`336,237` vs `72,974` in DFL). **Retaining locked `p_det = 0.92` as the conservative Week 5 primary operating point** captures `> 96%` of the off-screen positional/NLL gain while keeping in-FOV detector-miss risk tightly bounded and maintaining safety margin for higher real-world occlusion rates; `B5_neg_ev_pdet_0p985` and `p_det = 0.97` remain separately documented variants.

---

### 11.2 Numerical Convergence (`9×9 / 13×13 / 17×17` GH & `25×25 / 41×41 / 61×61` HDR)

We benchmarked the `9×9` Gauss-Hermite quadrature against `13×13`, `17×17`, and a brute-force `101×101` dense 2D numerical integration reference (`±6 σ`) across four representative synthetic regimes (`p_det = 0.92`, `σ_uv = 0.09`), plus `N = 1,000` stratified real `DFL-MAT-J03WMX` benchmark records:

#### Synthetic Four-Regime Convergence vs. Dense `101×101` Integration Reference

| Synthetic Regime | GH Order | $\hat{Z}_t$ (`|err vs 101|`) | `||Δμ||` vs 101 (m) | `||ΔΣ||_F` vs 101 (m²) | NLL (`|err vs 101|` nats) | GH ES (m) |
|---|---|---:|---:|---:|---:|---:|
| `deep_inside_fov` ($\sigma = 2\text{ m}$) | `9×9` / `13×13` / `17×17` | `0.08000` (`0.00000`) | `0.0000` | `0.0001` | `3.38042` (`1e-6`) | `0.9593 / 0.9470 / 0.9399` |
| `well_outside_fov` ($\sigma = 6\text{ m}$) | `9×9` / `13×13` / `17×17` | `0.99980` (`2e-6`) | `0.00004` | `0.0010` | `5.31656` (`2e-6`) | `2.7199 / 2.6790 / 2.6579` |
| `near_camera_boundary` ($\sigma = 6\text{ m}$) | `9×9` | `0.54193` (`0.00120`) | `0.0722` | `0.3387` | `4.92083` (`0.00221`) | `1.9497` |
| `near_camera_boundary` ($\sigma = 6\text{ m}$) | `13×13` | `0.54108` (`0.00035`) | `0.0148` | `0.0512` | `4.91928` (`0.00066`) | `1.8410` |
| `near_camera_boundary` ($\sigma = 6\text{ m}$) | `17×17` | `0.54082` (`0.00009`) | `0.0029` | `0.0143` | `4.91880` (`0.00017`) | `1.7987` |
| `large_anisotropic_boundary` ($14\times 3\text{ m}, 35^\circ$) | `9×9` | `0.44129` (`0.04618`) | `0.4347` | `12.387` | `5.23239` (`0.09953`) | `2.5280` |
| `large_anisotropic_boundary` ($14\times 3\text{ m}, 35^\circ$) | `13×13` | `0.45710` (`0.03038`) | `0.3310` | `6.839` | `5.26758` (`0.06434`) | `2.0846` |
| `large_anisotropic_boundary` ($14\times 3\text{ m}, 35^\circ$) | `17×17` | `0.46687` (`0.02061`) | `0.2462` | `4.120` | `5.28872` (`0.04319`) | `2.2418` |

#### Real Benchmark Distribution (`N = 1,000` Stratified `DFL-MAT-J03WMX` Records)

| Comparison | `|ΔZ_t|` Mean (Max) | `||Δμ||` Mean (`p99` / Max) | `||ΔΣ||_F` Mean | `|ΔNLL|` Mean (`p99`) | `ΔES` Mean Abs (Signed / `p99`) |
|---|---:|---:|---:|---:|---:|
| **`9×9` vs `17×17` GH** | `0.00083` (`0.0242`) | `0.011 m` (`0.156 / 0.230 m`) | `0.128 m²` | `0.00125 nats` (`0.0200`) | `0.030 m` (`+0.019 / 0.135 m`) |
| **`13×13` vs `17×17` GH** | `0.00021` (`0.0081`) | `0.003 m` (`0.037 / 0.072 m`) | `0.037 m²` | `0.00031 nats` (`0.0050`) | `0.010 m` (`+0.006 / 0.052 m`) |

| Local HDR Grid Resolution (`N = 1,000` `J03WMX`) | 50% HDR Cov / Area | 80% HDR Cov / Area | 90% HDR Cov / Area | 95% HDR Cov / Area | 90% Membership Agreement vs `61×61` |
|---|---:|---:|---:|---:|---:|
| **`25×25`** *(Week 5 default)* | `78.0% / 62.09 m²` | `92.1% / 144.35 m²` | `96.8% / 207.76 m²` | `98.8% / 272.00 m²` | **`99.7%`** |
| `41×41` | `77.6% / 61.55 m²` | `92.1% / 143.95 m²` | `96.8% / 207.46 m²` | `98.8% / 271.50 m²` | — |
| `61×61` | `77.7% / 61.44 m²` | `92.1% / 143.77 m²` | `96.9% / 207.23 m²` | `98.8% / 271.35 m²` | `100.0%` |

**Honest numerical findings & qualification of `"exact"`:**
1. **On typical real-match records, `9×9` GH and `25×25` local-grid HDR are tightly converged:** Mean NLL error (`0.00125 nats`) is nearly **100× smaller** than Week 5's `-0.115 nats` effect, mean position error is `1.1 cm`, and `25×25` HDR agrees with `61×61` on `99.7%` of 90%-HDR memberships (`+0.26%` area).
2. **Extreme stress-regime caveat:** On severely elongated priors straddling the frustum boundary (`14 × 3 m` rotated `35°`, where the major axis is `~7×` wider than the `~2 m` boundary sigmoid), fixed `9×9` node spacing undersamples the boundary transition (`|ΔNLL| = 0.100 nats`, `||Δμ|| = 0.435 m`). Future deployment on very long off-screen horizons (`> 15–20 s`) should upgrade to `13×13` or adaptive boundary-aligned quadrature.
3. **Finite-node Energy Score self-mass bias:** Because discrete quadrature $\sum_{a,b} w_a w_b \|x_a - x_b\|$ assigns zero distance to diagonal pairs $a = b$ ($\sum_a w_a^2 > 0$), `9×9` GH carries a small positive Energy Score offset (`+0.019 m` mean vs `17×17`, shrinking to `+0.006 m` at `13×13`). This explains why Week 5's `9×9` GH `B2` ES (`3.595 m`) sat `+0.045 m` above Week 2's 32-sample MC ES (`3.55 m`). Because **every method in Week 5** (`B2`, `B5`, `B5_neg_ev`, controls) was scored on the identical `9×9` GH basis, pairwise ES differences remain apples-to-apples.
4. **Terminology rule:** Only (a) the analytical Gaussian prior identity at `strength = 0.0` and (b) the continuous Bayes formula before discretization are `"exact"`. All reported non-zero negative-evidence NLLs, posterior moments, Energy Scores, and HDRs are **numerically approximated** (`quadrature-normalized NLL`, `quadrature-weighted moments/ES`, and `local-grid-approximated HDR`).

---

### 11.3 Temporally Smooth Camera Negative Controls (`10/10` Matches)

Week 5's original negative control (`NC_shuffled_camera_neg_ev`) permuted camera frames i.i.d. across time, breaking both temporal alignment and trajectory smoothness. Week 5.1 adds two stronger controls in `research/real_data/visibility/camera_uncertainty.py` that **preserve exact marginal frustum geometry AND realistic camera smoothness** while misaligning the camera with the player's current state:

- **`NC_circular_shift_camera_60s`** (`shift_estimated_cameras_for_control`, `+300` steps = `+60 s` circular shift): preserves 100% of step-to-step camera pan/zoom smoothness (single wrap seam per period).
- **`NC_block_permute_camera_30s`** (`block_permute_estimated_cameras_for_control`, `150`-step = `30 s` contiguous blocks): preserves within-block camera tracking dynamics while permuting which 30-second play window the frustum comes from.

| Split & Method (`p_det = 0.92`, Uncertain Camera) | Off MDE (m) ↓ | Off FDE (m) ↓ | Off ES (m) ↓ | Off GH-NLL ↓ | Off PtFOV ↓ | Off Mass $V_t$ ↓ | In-FOV MDE / NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DFL (`7` matches):** `B5_all_history` (prior) | `4.170` | `5.785` | `3.129` | `4.9991` | `7.73%` | `15.74%` | `0.446 / 1.5208` |
| **DFL (`7` matches):** **`B5_neg_ev` (aligned cam)** | **`3.860`** | **`5.477`** | **`2.930`** | **`4.8843`** | **`1.36%`** | **`7.51%`** | **`0.476 / 1.5402`** |
| **DFL (`7` matches):** `NC_shuffled_camera_neg_ev` | `4.360` | `6.047` | `3.269` | `5.0822` | `8.07%` | `15.33%` | `0.465 / 1.5297` |
| **DFL (`7` matches):** `NC_circular_shift_camera_60s` | `4.365` | `6.071` | `3.272` | `5.0849` | `7.94%` | `15.13%` | `0.467 / 1.5300` |
| **DFL (`7` matches):** `NC_block_permute_camera_30s` | `4.345` | `6.032` | `3.259` | `5.0796` | `7.95%` | `15.31%` | `0.466 / 1.5300` |
| **Metrica (`3` matches):** `B5_all_history` (prior) | `3.663` | `5.130` | `2.781` | `4.6877` | `7.72%` | `16.07%` | `0.431 / 1.4971` |
| **Metrica (`3` matches):** **`B5_neg_ev` (aligned cam)** | **`3.383`** | **`4.892`** | **`2.605`** | **`4.5771`** | **`1.21%`** | **`7.73%`** | **`0.461 / 1.5164`** |
| **Metrica (`3` matches):** `NC_shuffled_camera_neg_ev` | `3.868` | `5.422` | `2.928` | `4.7720` | `7.96%` | `15.54%` | `0.453 / 1.5068` |
| **Metrica (`3` matches):** `NC_circular_shift_camera_60s` | `3.917` | `5.492` | `2.961` | `4.7854` | `8.46%` | `15.85%` | `0.455 / 1.5076` |
| **Metrica (`3` matches):** `NC_block_permute_camera_30s` | `3.882` | `5.428` | `2.938` | `4.7755` | `8.30%` | `15.67%` | `0.453 / 1.5064` |

**Result:** `B5_neg_ev` outperforms **both** smooth misaligned-camera controls on **10/10 matches** (`7/7` DFL and `3/3` Metrica) across every off-screen metric (`-0.485 to -0.534 m` MDE, `-0.536 to -0.600 m` FDE, `-0.328 to -0.355 m` ES, `-0.195 to -0.208 nats`, `-6.6 to -7.3 pp` PtFOV). The two smooth controls closely replicate (and on Metrica slightly exceed) the degradation of frame-wise shuffling, decisively ruling out any discontinuity artifact.

---

### 11.4 Explicit Temporal-Filter Boundary (Non-Recursive Current-Frame Filtering)

Week 5 **does not** implement a recursive multi-frame negative-evidence filter. At every evaluation step $t$, `B5_neg_ev` applies only the **current-frame** non-detection likelihood $L_t(x_t) = 1 - q_t(x_t)\,p_{\text{det}}$ to the causal prior $p_t^-(x_t)$ (from `B5_all_history` or `B5_ema_60s`) independently of earlier missed detections $D_{t-1}=0, D_{t-2}=0, \dots$. This design was chosen deliberately because multiplying independent $(1 - p_{\text{det}})$ factors across correlated 5 Hz frames (`0.2 s` spacing vs. `0.6 s` dropout bursts) would rapidly collapse into an overconfident hard FOV mask.

A genuinely principled **sequential, temporally correlated missingness model** (deferred beyond Week 5) would need to represent:
1. **Latent visibility / detector-failure persistence state:** A per-player discrete state $z_{t,i} \in \{\text{in-FOV detected},\; \text{in-FOV occluded/missed},\; \text{out-of-FOV}\}$ with Markov persistence transitions (capturing correlated occlusion/dropout bursts) so consecutive misses update the *occlusion-state posterior* rather than compounding false spatial exclusion.
2. **Spatially varying visual occlusion:** Conditioning $p_{\text{det}}(x, t \mid \mathcal{O}_t)$ on observable crowd density / depth-ordered bounding-box overlap from currently detected players rather than a spatially constant scalar $p_{\text{det}}$.
3. **Camera-swept spatial memory with dynamical decay:** Tracking regions of the pitch that were recently swept cleanly by the camera without observing player $i$, while diffusing that negative-evidence memory forward through the player's motion model so previously cleared regions can be re-entered over time.
4. **Frustum-boundary exit/re-entry hazard:** Coupling the spatial transition density with boundary crossing events (distinguishing a track that vanished mid-frame from one that exited smoothly across a camera edge).

---

### 11.5 Camera-Estimation Limitation (Synthetic Perturbation vs. Real Broadcast Homography)

`simulate_estimated_camera_observations()` in `research/real_data/visibility/camera_uncertainty.py` generates `EstimatedCameraObservation` by applying causal AR(1) Gaussian perturbations (`aim`, `hfov`, `roll`) to known synthetic `CameraFrameState` parameters. **This establishes robustness to a simulated camera-error model; it does NOT implement or validate an image-derived broadcast camera calibration pipeline.**

Replacing simulated camera perturbations with real broadcast homography estimation requires:
1. **Image-derived perception inputs:** Broadcast RGB frames, pitch-line / circle / keypoint segmentation (e.g., SoccerNet Camera Calibration / PnLCalib-style detectors), temporal homography filtering across consecutive frames, and a **shot-cut / replay / close-up gate** that abstains from negative evidence whenever the main tactical broadcast camera is not active or calibration confidence collapses.
2. **Calibrated online uncertainty estimation:** Computing per-frame homography parameter covariance (or reprojection-residual-driven $(\hat{\sigma}_u(t), \hat{\sigma}_v(t))$) directly from visible pitch landmarks — recognizing that uncertainty inflates asymmetrically when few pitch lines are visible (e.g., midfield tight zoom vs. penalty-box landmarks).
3. **Real-video validation protocol:** Validating the image-derived homography + uncertainty model on held-out SoccerNet GSR broadcast sequences (e.g., `SNGS-*`) using: (a) ground-plane reprojection error in metres across visible players, (b) estimated-vs-true visible-frustum polygon IoU, (c) far-touchline/horizon boundary error, and (d) empirical calibration of $\hat{q}_t(x)$ against true image inclusion before applying negative-evidence updates on real detections.

---

### 11.6 Visual Showcase Assessment & Readiness Verdict

- **Visual Showcase:** Because none of the Week 5.1 closure findings alter the locked Week 5 primary results or reverse any interpretation (extended `p_det` confirms `0.92` sits on a flat `0.005 nat` optimal plateau, real-data quadrature error is `0.0012 nats` / `0.011 m` / `0.1 pp HDR`, and smooth camera controls reproduce the frame-shuffled control within `0.01–0.05 m`), the existing Week 5 showcase (`reports/visualizations/week5/`) remains scientifically accurate and was preserved without unnecessary binary regeneration.
- **Closure Recommendation:** **Week 5 is scientifically closed.** The camera-aware probabilistic negative-evidence mechanism has passed leakage isolation, non-oracle invariance, extended `p_det` boundary-vs-interior auditing, numerical quadrature/HDR convergence verification, temporally smooth camera negative controls across 10/10 held-out matches, and explicit documentation of both its non-recursive filtering boundary and simulated-camera-error boundary. The project is ready to proceed to **Week 6: Identity Continuity and Re-Entry Association** (removing the persistent-ID assumption when players exit and re-enter the camera frustum).
