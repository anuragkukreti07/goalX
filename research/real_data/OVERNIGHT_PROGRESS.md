# Overnight Autonomous Research Progress Log

## Current State

- **Git branch:** `feat/offscreen-research`
- **Base branch & commit:** `origin/feat/real-data-foundation` (`aa389dfc5cadd79bf011aa66de38128f907fa005`)
- **Week 1–6 Commits:** `f389a6c`, `b19fbde`, `321e2f3`, `5debd62`, `1192848`, `74bdc36`, `aeedf59`, `96be7fa`, `88a87a3`, `d7d4b03`, `f796950`, `5a4038f`, `a67ef83`, `cf5fed0`, `414571e`, `bf10d9f`.
- **Last completed phase:** Week 6.1.1 R5 Candidate-Graph & Assignment Consistency Closure (`docs/WEEK6_IDENTITY_CONTINUITY_AND_REENTRY.md` §6.7, `evaluation/week6_1_1_consistency_audit.py`, `week6_1_1_consistency_audit.json`, reproducible showcase provenance `reports/visualizations/week6/manifest.json`). Week 6 is **scientifically closed**.
- **Environment:** `.venv312` (Python 3.12.10, unmodified; zero packages added)
- **Disk space (C:):** `>580 GB` free (all raw & normalized data untouched; outputs under Git-ignored `data/external/normalized/{cache_5hz,week2_cache,week2_outputs,week3_outputs,week4_outputs,week5_outputs,week6_outputs}/`).

## Key Week 6 Findings (`docs/WEEK6_IDENTITY_CONTINUITY_AND_REENTRY.md`)

- **Level A (10 Full-Pitch Matches: 7 DFL LOMO + 3 Metrica Zero-Shot, `103,576` re-entries, 5% noisy team, uncertain camera, zero persistent IDs):**
  - Unanimous 7/7 DFL LOMO interior tuning: `unknown_log_prior = -3.5`, `tau_accept = 0.40`.
  - `R5_global_bipartite`: **DFL `91.5%` F1** (`93.8%` precision, `5.8%` false rate vs `R1`'s `14.3%`, `0.674` NLL, `0.012` ECE, `0` duplicate collisions vs `R4`'s `381`) and **Metrica zero-shot `93.3%` F1** (`94.7%` precision, `5.1%` false rate vs `R1`'s `12.8%`, `0.525` NLL, `0.010` ECE). Beats `R1` on `10/10` matches!
  - Hard genuine off-screen exits (`camera_excluded_offscreen`, `N=23,764` DFL): `69.7%` correct, `81.4%` precision, `14.4%` honest abstention, `15.9%` false (`> 10 s` gaps: `41.1%` correct, `31.6%` abstained — proving long gaps require visual Re-ID).
  - **Downstream Full-Pitch Spatial Reconstruction:** Recovers **`88.3%`** (DFL: `5.491 → 4.051 m` vs `3.861 m` persistent-ID UB) and **`90.2%`** (Metrica: `4.961 → 3.570 m` vs `3.419 m` persistent-ID UB) of the off-screen `B5+NegEv` MDE gap without persistent IDs!
  - **Spatial Prior & Robustness Ablations (`J03WMX`):** `B2 → B5 → B5_neg_ev` cuts association NLL `0.654 → 0.624 → 0.554 nats`; degrades smoothly up to `30%` team corruption & full team drop; beats `R1` on `4/4` camera policies.
- **Level B (Real 1080p Broadcast SoccerNet GSR 2024 Valid, strictly separated):**
  - Across `58` real clips (`774` real re-entries, geometry-only, zero team labels): `R5_geom` cuts false matches `4.7×` vs `R1` (`36.3% → 7.8%`, precision `58.2% → 79.3%`, NLL `2.98 → 2.07 nats`).
  - Across top `15` real `1080p` clips (`343` real re-entries, `2,250` decoded frames): causal torso+shorts RGB descriptors (`R5_visual_appearance_no_team`, zero GT team labels) beat geometry-only `R5` on **`15/15` clips** (`F1 43.5% → 59.0%`, `Top-1 58.6% → 66.9%`, `NLL 2.04 → 1.68 nats`) while keeping false rate at `7.3%`. Level C live perception remains explicitly future work.

## Next Action (Week 7 / Level C Planning)

Do not begin Week 7 autonomously yet. Next phase will target the Level C real broadcast perception front-end (live image-derived homography + calibrated uncertainty + shot-cut gating, live detection/tracking under crowd occlusion, and visual team clustering / Re-ID / jersey recognition).
