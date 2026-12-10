# Overnight Autonomous Research Progress Log

## Current State

- **Git branch:** `feat/offscreen-research`
- **Base branch & commit:** `origin/feat/real-data-foundation` (`aa389dfc5cadd79bf011aa66de38128f907fa005`)
- **Week 1–3 Commits:** `f389a6c`, `b19fbde`, `321e2f3`, `5debd62`, `1192848`, `74bdc36`, `aeedf59`, `96be7fa`, `88a87a3`.
- **Last completed phase:** Week 4 — Context-Aware Off-Screen State Estimation (`docs/WEEK4_CONTEXT_AWARE_ESTIMATION.md`).
- **Environment:** `.venv312` (Python 3.12.10, unmodified; zero packages added)
- **Disk space (C:):** `>580 GB` free (all raw & normalized data untouched; outputs under Git-ignored `data/external/normalized/{cache_5hz,week2_outputs,week3_outputs,week4_outputs}/`).

## Key Week 4 Findings

- **Data & causality audit (10/10 matches):** Static provider `roles` and `goalkeeper` labels are absent in Metrica `Sample_Game_1/2` (`0/23`, `0/22`) and incompatible across datasets; `team_ids` is universally present (`2` teams in `10/10` matches) with median `5–6` visible & causally co-observed teammates per off-screen target. Added `simulate_ball_observations()` so invisible/dropped ball positions are strictly masked to `NaN`. Naive online ball regression suffers from viewport selection bias; bounded causal ball displacement avoids extrapolation blowup.
- **Primary non-oracle `B5_team_shape_context` (unanimous `lambda_team=1.0, pair_var_floor_m2=16.0` across 7/7 DFL LOMO folds):**
  - **DFL 7-match LOMO (`<= 10 s`, `camera_excluded_offscreen`):** MDE `4.17 m` vs `B2 4.81 m` (`-0.64 m`, `7/7`), FDE `5.78` vs `7.08 m` (`-1.29 m`, `7/7`), Energy Score `3.09` vs `3.55 m` (`-0.46 m`, `7/7`), Gaussian NLL `5.00` vs `5.19 nats`, `8.0 s` MDE `7.73` vs `9.24 m` (`-1.50 m`, `7/7`), 90% HDR `94.3% / 283 m²` vs `93.3% / 363 m²` (`-22.1%` sharper). Also beats oracle-conditioned `B4` on `7/7` matches (`ES 3.09 vs 3.63 m`).
  - **Metrica 3-match zero-shot (zero Metrica tuning, zero provider roles):** MDE `3.66` vs `B2 4.18 m` (`-0.51 m`, `3/3`), FDE `5.13` vs `6.20 m` (`-1.07 m`, `3/3`), Energy Score `2.74` vs `3.16 m` (`-0.42 m`, `3/3`), Gaussian NLL `4.69` vs `4.88 nats`, 90% HDR `96.2% / 272 m²` vs `95.3% / 354 m²` (`-23.0%` sharper).
  - **Fortuna grouped sensitivity:** Improves over `B2` in both disjoint directions (`4.30 / 3.18 m` vs `4.94 / 3.65 m` on Fortuna 5; `3.85 / 2.87 m` vs `4.46 / 3.32 m` on non-Fortuna 2).
- **Ball vs. Team vs. Combined & Negative Controls:** `B5_ball_delta_ablation` yields a small real gain (`-0.05 m` ES DFL / `-0.07 m` Metrica, beating `NC_shuffled_ball` `3.77 / 3.34 m`). `B5_team_ball_combined` adds negligible value over `B5_team` (`+0.001 m` ES DFL / `-0.004 m` Metrica), showing observable teammates already mediate collective team response to ball motion. `B5_team` crushes `NC_shuffled_team` on `10/10` matches (`-0.36 m` ES DFL / `-0.35 m` Metrica).
- **Candid failure modes:** Counter-formation individual runs (`DFL-OBJ-0002F5`, `+6.80 m` regression vs `B2`), stationary goalkeepers dragged by late attacking team pushes (`DFL-OBJ-0002DR`, `+5.15 m`), dead-ball stoppages in Metrica (where gain drops to `-0.03 m` MDE / `-0.15 m` ES vs `-0.75 / -0.55 m` in active play), and higher non-oracle point FOV violation (`7.7%` vs `B2 3.6%`).

## Next Action (Week 5 Start)

Begin Week 5 on `feat/offscreen-research`: address identity association / re-entry uncertainty (relaxing the known-track-ID assumption on re-entry) and evaluate whether any compact learned model is justified beyond the strong training-free `B5_team_shape_context` baseline.
