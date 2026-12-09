# Overnight Autonomous Research Progress Log

## Current State

- **Git branch:** `feat/offscreen-research`
- **Base branch & commit:** `origin/feat/real-data-foundation` (`aa389dfc5cadd79bf011aa66de38128f907fa005`)
- **Week 1 Foundation + QA Commits:** `f389a6c`, `b19fbde`
- **Week 2 Part A Preflight QA Commit:** `321e2f3` (`research: correct data provenance and synchronization reporting`)
- **Last completed phase:** Week 2 — Projective Camera-Frustum Simulator & Causal Kinematic Baselines (`B0–B4`), full 7-fold DFL LOMO + Fortuna grouped sensitivity + 3-match Metrica zero-shot + 4-policy check + 7 visual diagnostics + documentation.
- **Environment:** `.venv312` (Python 3.12.10, unmodified; zero packages added)
- **Disk space (C:):** `>580 GB` free (all raw & normalized data preserved untouched; Week 2 caches & outputs live under Git-ignored `data/external/normalized/{cache_5hz,week2_outputs}/`).

## Files Added / Updated in Week 2 (Part B)

- `research/real_data/visibility/camera.py` — parameterized projective pinhole/PTZ camera, homography guards, unclipped & pitch-clipped trapezoidal polygons, exact containment & clipping.
- `research/real_data/visibility/policies.py` — 4 causal 25 Hz synthetic broadcast camera policies (`tight_follow`, `medium_broadcast`, `wide_tactical`, `high_lag_broadcast`), pan/zoom lag, dead-zone, deterministic jitter.
- `research/real_data/visibility/visibility_sim.py` — 4-class missingness taxonomy (`visible_and_detected`, `in_fov_detector_miss`, `camera_excluded_offscreen`, `unknown_or_unavailable`) using unclipped projective frustum and independent Markov detector dropout.
- `research/real_data/baselines/contract.py` — standardized `CausalProvenance` and `PredictionRecord` contract with strict runtime validation.
- `research/real_data/baselines/kinematic.py` — causal training-free `B0` (abstain), `B1` (last-observed + diffusion), `B2` (windowed damped CV), `B3` (exact continuous-time OU-velocity Kalman), and `B4` (OU-Kalman conditioned on extended-pitch FOV complement via 3-component defensive importance sampling; `uses_oracle_visibility_category=True`, never applied to `in_fov_detector_miss`).
- `research/real_data/configs/week2_benchmark.json` — reproducible Week 2 experiment configuration and seeds.
- `research/real_data/evaluation/data_loader.py` — v1.0/v1.2 normalized `.csv.gz` loader (25 Hz ball driver + 5 Hz athlete GT with Git-ignored `.npz` caching).
- `research/real_data/evaluation/week2_metrics.py` — match-level MDE, FDE, horizon-stratified error, Energy Score (2D CRPS), exact Gaussian NLL, Silverman-bandwidth truncated 2D KDE NLL, 50/80/90% HDR coverage & area, FOV violation & kinematic diagnostics.
- `research/real_data/evaluation/week2_benchmark.py` — 7-fold DFL LOMO (train-only tuning), Fortuna 5-vs-2 grouped sensitivity, Metrica 3-match zero-shot, 4-policy + legacy rectangular mask reference comparison.
- `research/real_data/evaluation/week2_plots.py` — generates 7 diagnostic PNGs (including candid 36.3 m off-screen sprint failure case).
- `research/real_data/evaluation/test_week2.py` — 11 deterministic unit tests enforcing all 12 causality, geometry, degeneracy, FOV-complement, goalkeeper-apron, covariance, and reproducibility invariants.
- `docs/WEEK2_SIMULATOR_AND_BASELINES.md` & `research/real_data/README.md` — full Week 2 technical specification, results tables, candid limitations, and reproduction commands.

## Key Week 2 Verification Summary

- **DFL 7-Match LOMO (`camera_excluded_offscreen`, `medium_broadcast`, `age <= 10 s`):**
  - `B0`: `0.0%` coverage | `B1`: MDE `7.20 ± 0.51 m`, ES `5.27 m`, sample FOV viol `19.6%`
  - `B2`: MDE `4.81 ± 0.36 m`, ES `3.55 m`, sample FOV viol `12.8%`, 90% HDR `93.3% / 363 m²`
  - `B3`: MDE `4.94 ± 0.38 m`, ES `3.84 m`, sample FOV viol `14.9%`, 90% HDR `99.0% / 842 m²`
  - `B4` (oracle vis): MDE **`4.80 ± 0.31 m`** (`8.0 s` MDE **`8.89 m`**), ES `3.74 m`, sample FOV viol **`0.00%`**, 90% HDR `97.3% / 521 m²`
- **DFL LOMO `in_fov_detector_miss`:** `B4` identically matches `B3` (`MDE 0.51 m`, `NLL 1.39 nats`), confirming zero leakage of FOV-complement forcing onto in-FOV detector misses.
- **Metrica 3-Match Zero-Shot:** `B1: 6.50 m`, `B2: 4.18 m (ES 3.16 m)`, `B3: 4.30 m (ES 3.50 m)`, `B4: 4.28 m (ES 3.45 m, 8.0 s 7.99 m, sample FOV viol 0.00%)`.
- **Visual diagnostics:** All 7 PNGs verified under `data/external/normalized/week2_outputs/plots/`.

## Next Action (Week 3 Start)

Begin Week 3 on `feat/offscreen-research`: formalize the unified benchmark harness, statistical reporting discipline (paired match-level effect summaries without inflating correlated frames), expanded `B2`/`B3` calibration grid (`sigma_a < 2.0`), and automated leakage audit suite prior to Week 4 tactical/team-shape estimators.
