# Overnight Autonomous Research Progress Log

## Current State

- **Git branch:** `feat/offscreen-research`
- **Base branch & commit:** `origin/feat/real-data-foundation` (`aa389dfc5cadd79bf011aa66de38128f907fa005`)
- **Week 1–5 Commits:** `f389a6c`, `b19fbde`, `321e2f3`, `5debd62`, `1192848`, `74bdc36`, `aeedf59`, `96be7fa`, `88a87a3`, `d7d4b03`, `f796950`, `5a4038f`, `a67ef83`.
- **Last completed phase:** Week 5.1 Scientific Closure Audit (`docs/WEEK5_CAMERA_AWARE_NEGATIVE_EVIDENCE.md` §11, `evaluation/week5_1_closure_audit.py`, `week5_1_closure_audit.json`). Week 5 is **scientifically closed**.
- **Environment:** `.venv312` (Python 3.12.10, unmodified; zero packages added)
- **Disk space (C:):** `>580 GB` free (all raw & normalized data untouched; outputs under Git-ignored `data/external/normalized/{cache_5hz,week2_outputs,week3_outputs,week4_outputs,week5_outputs}/`).

## Key Week 5 & 5.1 Findings (`docs/WEEK5_CAMERA_AWARE_NEGATIVE_EVIDENCE.md`)

- **Observability & leakage isolation:** Stripped simulator `ball_input` and true polygons via sanitized `EstimatedCameraObservation`; modeled causal AR(1) homography noise (`1.5 m` aim, `1.5°` HFOV, `0.5°` roll, `τ = 2 s`) and projective boundary uncertainty (`σ_uv = 0.09`). Exact-camera and hard-FOV-mask runs strictly isolated as diagnostics.
- **Locked Week 5 primary (`B5_all_history -> B5_neg_ev`, `p_det = 0.92`, 10/10 held-out matches, zero Metrica tuning):**
  - **DFL 7-match LOMO (`camera_excluded_offscreen`, `<= 10 s`):** MDE `4.170 -> 3.860 m` (`-0.310 m`, `7/7`), FDE `5.785 -> 5.477 m` (`-0.307 m`, `7/7`), ES `3.129 -> 2.930 m` (`-0.199 m`, `7/7`), Quadrature-Normalized NLL `4.999 -> 4.884 nats` (`-0.115`, `7/7`), 90% HDR `94.3% / 283 m² -> 94.4% / 256 m²`, Point FOV violation `7.73% -> 1.36%` (`-82%`), Mass in True FOV `15.74% -> 7.51%` (`-52%`).
  - **Metrica 3-match zero-shot:** MDE `3.663 -> 3.383 m` (`-0.280 m`, `3/3`), FDE `5.130 -> 4.892 m` (`3/3`), ES `2.781 -> 2.605 m` (`3/3`), Quadrature-Normalized NLL `4.688 -> 4.577 nats` (`3/3`), Point FOV violation `7.72% -> 1.21%` (`-84%`), Mass in True FOV `16.07% -> 7.73%`.
- **Week 5.1 Scientific Closure Audit (`week5_1_closure_audit.json`, locked Week 2–5 primary outputs untouched):**
  1. **Extended `p_det ∈ [0.50, 0.99]`:** `0.92` was grid-boundary constrained; train-only DFL LOMO finds unanimous interior optima at `0.985` (all-`D=0` NLL, `4.2827` vs `4.2834` at `0.99`) and `0.97` (all-`D=0` ES, `2.4889`). Moving `0.92 -> 0.985` gains only `-0.011 m` DFL / `-0.001 m` Metrica off-screen MDE while worsening off-screen FDE (`+0.008 / +0.028 m`) and more than doubling in-FOV miss penalty (`+0.046 / +0.049 m`, `+0.027 nats`), validating locked `0.92` as a well-calibrated conservative operating point.
  2. **Numerical convergence (`9×9 / 13×13 / 17×17` GH & `25×25 / 41×41 / 61×61` HDR):** On `N = 1,000` real `J03WMX` records, `9×9` vs `17×17` mean `|ΔNLL| = 0.00125 nats`, `||Δμ|| = 0.011 m`, `|ΔZ_t| = 0.00083`, `ΔES = +0.019 m` (discrete self-mass offset that cancels across baselines); `25×25` vs `61×61` HDR has `99.7%` 90%-membership agreement (`+0.26%` area). Stress test reveals larger error (`0.100 nats`) on extreme `14×3 m` rotated boundary priors. Qualified `"exact"` across code and docs.
  3. **Temporally smooth camera negative controls (`10/10` matches):** `B5_neg_ev` beats both `NC_circular_shift_camera_60s` (`-0.505 m` DFL / `-0.534 m` Metrica MDE) and `NC_block_permute_camera_30s` (`-0.485 / -0.499 m` MDE) on `10/10` matches, matching `NC_shuffled_camera_neg_ev` and ruling out discontinuity artifacts.
  4. **Explicit boundaries documented:** Non-recursive current-frame filtering (no multi-frame missed-detection accumulation) and simulated synthetic camera perturbation (`simulate_estimated_camera_observations`) vs. real image-derived broadcast homography calibration.

## Next Action (Week 6 Start)

Begin Week 6 on `feat/offscreen-research`: relax the persistent `entity_id` assumption via probabilistic re-entry identity association and evaluate end-to-end integration / real broadcast homography error behavior.
