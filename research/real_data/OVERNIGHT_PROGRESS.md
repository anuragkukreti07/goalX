# Overnight Autonomous Research Progress Log

## Current State

- **Git branch:** `feat/offscreen-research`
- **Base branch & commit:** `origin/feat/real-data-foundation` (`aa389dfc5cadd79bf011aa66de38128f907fa005`)
- **Week 1 Foundation + QA Commits:** `f389a6c`, `b19fbde`
- **Week 2 Commits:** `321e2f3` (Part A preflight QA), `5debd62` (Part B simulator & baselines), `1192848` (Week 2 QA Closure), `74bdc36` (B4 grid fallback weighting).
- **Last completed phase:** Week 3 Final QA Closure — Evaluation Integrity, Calibration & Leakage Audit (`docs/WEEK3_EVALUATION_PROTOCOL.md`), closing 5-way FDE endpoint-censoring semantics against full 5 Hz timelines (DFL `21,680`: `13,655` observed natural, `7,958` age-window-censored, `67` period/stint-boundary-censored; Metrica `9,615`: `6,442` observed natural, `3,156` age-window-censored, `17` period/stint-boundary-censored; `0` gap/unknown), explicit `outside_pitch_rate` & `out_of_support_rate` denominators, combined-vs-independent two-period B4 KDE cache gate, complete age-band & horizon HDR/KDE denominators, Energy Score deterministic approximation wording, and quantified KDE `0.5 m` apron boundary-strip audit.
- **Environment:** `.venv312` (Python 3.12.10, unmodified; zero packages added)
- **Disk space (C:):** `>580 GB` free (all raw & normalized data untouched; Week 2/3 caches & outputs under Git-ignored `data/external/normalized/{cache_5hz,week2_outputs,week3_outputs}/`).

## Key Week 3 Findings & Corrections

- **Phase 1 — Period/Frame Identity Audit (10/10 matches):** `0` frame-ID collisions across periods in DFL and Metrica, but **all 10 matches reset `timestamp_s` to `0 s` at Period 2** and reuse `19–22` `entity_id`s per match. Grouping episodes by `entity_id` alone interleaved `14,266–37,776` cross-period transitions per match, corrupting `step_speed_gt_12mps_rate` (`11.15%–11.23%` -> true `0.03%–0.13%`) and shifting `fde_m` (`~0.01–0.06 m`). Fixed globally via explicit composite keys `(period, frame_id, entity_id)`, `(period, frame_id)`, `(period, frame_id, margin, grid_step)`, and `(period, entity_id)`, gated by a two-period collision regression test.
- **Phase 2C — Particle Tail-Truncation Bug Fixed:** Energy Score sensitivity audit caught a `+0.146 m` bias in `samples[:: m//48][:48]` dropping indices `240..255` of systematically resampled B4 mixture clouds. Replaced with `np.linspace(0, m-1, 64, dtype=int)` in `energy_score_from_samples` and `particle_kde_nll_and_hdr`; `cap=64` now agrees with exact `cap=256` within `0.012 m` (`B4` DFL ES improved `3.78 -> 3.63 m`, Metrica `3.49 -> 3.33 m`). Gaussian MC `M=32` verified within `0.002 m` of `M=512`.
- **Phase 2A/2B/2D — Calibration, KDE Subsampling & Denominators:** Added 50/80/90/95% HDR empirical coverage, signed error, absolute error, and area stratified by missingness category, age bands `(0,1]`, `(1,3]`, `(3,5]`, `(5,10]s`, and horizons. Verified `systematic_stride=5` KDE (`DFL: 67,250 / 336,237`; `Metrica: 28,690 / 143,443`) agrees with full `stride=1` within `+0.028 nats` / `-0.11 pp` on `J03WMX P1`. Added automatic `validate_metric_denominators()` checks on every report.
- **Phase 3 — Age-Window (`5/10/15/20 s`) & Robustness Sensitivity:** Kept `10.0 s` locked primary (`47.88%` DFL / `50.45%` Metrica retained). `B2` leads cleanly at `5–10 s`; `B4_oracle` overtakes `B2` on DFL MDE/ES at `15–20 s` (`6.13/4.62 m` at `15 s`; `6.95/5.27 m` at `20 s`) as retained off-screen fraction rises to `60–68%`. Margin (`2/5/8 m`), grid step (`1.5/2.5/4.0 m`), and camera/conditioning seed checks documented.
- **Phase 4 — Leakage Audit:** Extracted `run_split_protocol(..., on_tune_call=...)` and hardened `score_cache` key with full match/policy/seed/dropout/cutoff identity; spy test asserts zero test-match or Metrica leakage across all 7 DFL LOMO + 2 Fortuna grouped folds.
- **Phase 5 — Paired Match Comparisons:** Added `compute_paired_match_comparisons` (`B2 vs B3`: `7/7` DFL & `3/3` Metrica favor B2; `B3 vs B4_oracle`: `7/7` DFL & `3/3` Metrica favor B4 on ES; `B2 vs B4_oracle`: `7/7` DFL & `3/3` Metrica favor B2 on ES, `6/7` DFL favor B4 on `8.0 s` MDE) with strictly exploratory match bootstrap intervals.
- **Benchmark Rerun:** Reran both `week2_benchmark.py`, `week2_plots.py`, and `week3_audit.py` cleanly so all outputs reflect Phase 1 + Phase 2C corrections.

## Next Action (Week 4 Start)

Begin Week 4 on `feat/offscreen-research`: implement and evaluate training-free team-shape OU, role-anchored centroid voting, and ball/phase-conditioned estimators against the frozen Week 3 evaluation harness and locked kinematic baseline ladder.
