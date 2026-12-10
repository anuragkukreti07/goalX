# Overnight Autonomous Research Progress Log

## Current State

- **Git branch:** `feat/offscreen-research`
- **Base branch & commit:** `origin/feat/real-data-foundation` (`aa389dfc5cadd79bf011aa66de38128f907fa005`)
- **Week 1–4 Commits:** `f389a6c`, `b19fbde`, `321e2f3`, `5debd62`, `1192848`, `74bdc36`, `aeedf59`, `96be7fa`, `88a87a3`, `d7d4b03`.
- **Last completed phase:** Week 4.1 — Scientific Audit & Robustness Validation of `B5_team_shape_context` (`docs/WEEK4_1_B5_SCIENTIFIC_AUDIT.md`).
- **Environment:** `.venv312` (Python 3.12.10, unmodified; zero packages added)
- **Disk space (C:):** `>580 GB` free (all raw & normalized data untouched; outputs under Git-ignored `data/external/normalized/{cache_5hz,week2_outputs,week3_outputs,week4_outputs}/`).

## Key Week 4.1 Audit Findings (`docs/WEEK4_1_B5_SCIENTIFIC_AUDIT.md`)

- **Audit A (Fusion validity & dependence):** Corrected terminology from exact Bayesian posterior to generalized/tempered product-of-Gaussians (`tempered_pog`). Distinct teammate votes correlate strongly (`ρ_x = 0.76–0.86`, `ρ_y = 0.56–0.69`), justifying `B5`'s irreducible pair-variance floor. `B2` and `TeamOnly` residuals are mildly anti-correlated (`DFL mean: ρ_x = -0.098, ρ_y = -0.091`; negative in `9/10` matches). Train-only LOMO `B5_corr_inflated` improves ES/NLL/90% HDR sharpness on `7/7` DFL (`ES 3.090 -> 3.084`, `area 283 -> 264 m²`) and `3/3` Metrica zero-shot (`ES 2.744 -> 2.733`, `area 272 -> 253 m²`); worst-case `B5_fast_ci` degrades all scores (`7/7` DFL, `3/3` Metrica).
- **Audit B (Co-observation selection bias & temporal staleness):** Proven large viewport selection bias across `10/10` matches: true separation stretches `+9.5 to +12.3 m` off-screen vs. co-visible (`10.4–13.4 m` mean offset shift outfield; `16.1–25.2 m` for goalkeepers, including `24.27 m` for failure-case `DFL-OBJ-0002DR`). All-history Welford offsets become stale: causal `ema_60s` beats `all_history` across every metric on both DFL (`MDE 4.170 -> 4.099 m`, `ES 3.090 -> 3.040 m`, `90% HDR area 283 -> 251 m²`) and Metrica zero-shot (`MDE 3.663 -> 3.579 m`, `ES 2.744 -> 2.678 m`, `272 -> 238 m²`).
- **Audit C (Improved negative controls & 3-way mechanism decomposition):** Reclassified Week 4 `NC_shuffled_*` as diagnostic temporal perturbations. Under stricter availability-preserving (`NC_avail_preserving_team_shuffle`) and camera-consistent (`NC_in_frame_id_swap`) controls, `B5_team` wins `10/10` matches against both (`-0.118 m` MDE / `-0.089 m` ES vs `NC_in_frame_id_swap` on DFL; `-0.091 / -0.085 m` on Metrica). Decomposition of `B5` gain over `B2`: `~40%` static spatial-zone shrinkage, `~40%` live anonymous team-block translation, `~20%` role-specific pairwise teammate identity.
- **Audit D (Camera FOV consistency):** Mean predictive mass inside $V_t$ is `14.2–19.1%` (`6.0–8.7%` of targets have `>50%` mass inside $V_t$); point FOV violation quadruples with age (`~3%` at `0–2 s` -> `9.8–15.8%` at `5–10 s`) due to co-observation contraction bias + missing non-oracle negative-detection likelihood.
- **Audit F (Robustness on `DFL-MAT-J03WMX`):** `B5_team` beats `B2` on `4/4` camera policies (`tight_follow` `-1.25 m` MDE / `-0.91 m` ES; `wide_tactical` `-0.30 / -0.23 m`) and remains robust up to `25%` synthetic detector dropout (`-0.81 -> -0.86 m` MDE advantage over `B2`).

## Next Action (Week 5 Start)

Begin Week 5 on `feat/offscreen-research`: relax the persistent `entity_id` assumption (identity association / re-entry uncertainty), test a non-oracle soft negative-detection visibility filter (`p_miss > 0`), and treat `B5_team (ema_60s)` as the upgraded training-free bar before deciding whether any compact learned model is justified.
