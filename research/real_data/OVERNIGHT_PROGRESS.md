# Overnight Autonomous Research Progress Log

## Current State

- **Git branch:** `feat/offscreen-research`
- **Base branch & commit:** `origin/feat/real-data-foundation` (`aa389dfc5cadd79bf011aa66de38128f907fa005`)
- **Week 1 Foundation + QA Commits:** `f389a6c`, `b19fbde`
- **Week 2 Commits:** `321e2f3` (Part A preflight QA), `5debd62` (Part B simulator & baselines), plus Week 2 QA Closure hardening pass.
- **Last completed phase:** Week 2 QA Closure — 5 Hz out-of-support audit, `±5.0 m` stadium apron support alignment across B4 sampler and KDE/HDR scoring, safe adaptive+grid conditioning with explicit `FeasibleRegionUnavailableError` abstention, explicit `B4_oracle_conditioned_fov_ablation` labeling, complete unconditional vs. 10 s age-window coverage accounting, full benchmark re-run, and 16 Week 2 regression tests.
- **Environment:** `.venv312` (Python 3.12.10, unmodified; zero packages added)
- **Disk space (C:):** `>580 GB` free (all raw & normalized data untouched; Week 2 caches & outputs under Git-ignored `data/external/normalized/{cache_5hz,week2_outputs}/`).

## Key Week 2 QA Closure Findings

- **Out-of-support 5 Hz audit (`medium_broadcast`):** Old `±2.0 m` apron excluded `9,801` DFL (`2,358` off-screen) and `1,982` Metrica (`351` off-screen) 5 Hz targets. Adopting GoalX's pre-existing Week 1 `±5.0 m` run-off perimeter (`[-5, L+5] × [-5, W+5]`): `0` DFL out-of-support targets and `16` Metrica targets (`13` visible, `3` `in_fov_detector_miss`, `0` `camera_excluded_offscreen`).
- **Safe conditioning & path audit:** Removed unsafe clip-to-apron fallback and mixed stochastic+grid fallback; when `< 16` stochastic hits occur, stochastic points are discarded and ONLY the deterministic uniform-area grid (`1.0 m` / `0.25 m`) is weighted by target density `p(x)`. Unresolved complements raise `FeasibleRegionUnavailableError` citing resolution limits (`abstention_reason="no_feasible_point_at_configured_resolution"`). Full benchmark audit across all `1,182,602` evaluated B4 calls (`983,493` across 10 `medium_broadcast` matches + `199,109` across 4 `J03WMX` policies): `1,182,602` `importance_sampling`, `0` `deterministic_grid_fallback`, `0` `abstained_unresolved_complement`.
- **Consistent KDE/HDR support:** `particle_kde_nll_and_hdr()` normalizes on the exact `[-5, L+5] × [-5, W+5] \ V_t_unclipped` domain, flags out-of-support targets explicitly, and documents non-comparability of truncated KDE NLL vs. unbounded Gaussian NLL (Energy Score is primary cross-family proper score).
- **Coverage accounting (`camera_excluded_offscreen`, `eval_stride=2`):**
  - DFL (7 matches): `704,384` total eligible (`336,237` = `47.88%` within `<= 10 s`; `364,978` = `51.82%` exceeding `> 10 s`, median `21.4–26.8 s`, max `172.8–518.6 s`; `3,169` = `0.45%` cold-start). `B1–B4` conditional coverage (`<=10s` incl. cold-start) `99.07%`, overall coverage (all eligible) `99.55%`, `B0` `0.00%`.
  - Metrica (3 matches): `284,584` total eligible (`143,443` = `50.45%` within `<= 10 s`; `138,835` = `48.79%` exceeding `> 10 s`; `2,306` = `0.81%` cold-start). `B1–B4` conditional coverage `98.43%`, overall coverage `99.19%`.
- **Revised DFL LOMO (`<= 10 s`, `±5.0 m`):** `B2_windowed_damped_cv` leads aggregate MDE (`4.81 ± 0.36 m`), FDE (`7.07 ± 0.59 m`), Energy Score (`3.55 ± 0.24 m`), Gaussian NLL (`5.19 ± 0.19 nats`), and 90% HDR sharpness (`93.3% / 363 m²`). `B4_oracle_conditioned_fov_ablation` (`uses_oracle_visibility_category=True`) improves over non-oracle `B3` (`MDE 4.84 vs 4.94 m`, `ES 3.78 vs 3.84 m`, `90% HDR 567 vs 842 m²`), leads `8.0 s` MDE (`8.98 m` DFL / `8.07 m` Metrica), and satisfies `0.00%` sample FOV violation by construction.
- **Revised Metrica Zero-Shot (`<= 10 s`, `±5.0 m`):** `B2` leads aggregate MDE (`4.18 m`), FDE (`6.14 m`), ES (`3.16 m`), and Gaussian NLL (`4.88 nats`); `B3` (`4.30 m`, `ES 3.50 m`) vs. `B4` (`4.32 m`, `ES 3.49 m`, `8.0 s` `8.07 m`, `0` OOS, `0.00%` sample FOV viol).

## Next Action (Week 3 Start)

Begin Week 3 on `feat/offscreen-research`: formalize the unified benchmark harness, paired match-level statistical reporting, expanded `B2`/`B3` calibration grid (`sigma_a < 2.0`), long-horizon (`> 10 s`) evaluation protocols, and automated leakage audit suite prior to Week 4 tactical/team-shape estimators.
