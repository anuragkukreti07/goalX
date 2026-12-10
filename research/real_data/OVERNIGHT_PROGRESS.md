# Overnight Autonomous Research Progress Log

## Current State

- **Git branch:** `feat/offscreen-research`
- **Base branch & commit:** `origin/feat/real-data-foundation` (`aa389dfc5cadd79bf011aa66de38128f907fa005`)
- **Week 1–4.1 & Showcase Commits:** `f389a6c`, `b19fbde`, `321e2f3`, `5debd62`, `1192848`, `74bdc36`, `aeedf59`, `96be7fa`, `88a87a3`, `d7d4b03`, `f796950`, `5a4038f`.
- **Last completed phase:** Week 5 — Camera-Aware Negative Evidence & Visibility-Consistent Filtering (`docs/WEEK5_CAMERA_AWARE_NEGATIVE_EVIDENCE.md`, visual gallery `reports/visualizations/week5/index.html`).
- **Environment:** `.venv312` (Python 3.12.10, unmodified; zero packages added)
- **Disk space (C:):** `>580 GB` free (all raw & normalized data untouched; outputs under Git-ignored `data/external/normalized/{cache_5hz,week2_outputs,week3_outputs,week4_outputs,week5_outputs}/`).

## Key Week 5 Findings (`docs/WEEK5_CAMERA_AWARE_NEGATIVE_EVIDENCE.md`)

- **Observability & leakage isolation:** Stripped simulator `ball_input` and true polygons via sanitized `EstimatedCameraObservation`; modeled causal AR(1) homography noise (`1.5 m` aim, `1.5°` HFOV, `0.5°` roll, `τ = 2 s`) and projective boundary uncertainty (`σ_uv = 0.09`). Exact-camera and hard-FOV-mask runs strictly isolated as diagnostics.
- **Unanimous 10/10 held-out match gains (`B5_all_history -> B5_neg_ev`, LOMO unanimous non-oracle `p_det = 0.92`, zero Metrica tuning):**
  - **DFL 7-match LOMO (`camera_excluded_offscreen`, `<= 10 s`):** MDE `4.170 -> 3.860 m` (`-0.310 m`, `7/7`), FDE `5.785 -> 5.477 m` (`-0.307 m`, `7/7`), ES `3.129 -> 2.930 m` (`-0.199 m`, `7/7`), Exact NLL `4.999 -> 4.884 nats` (`-0.115`, `7/7`), 90% HDR `94.3% / 283 m² -> 94.4% / 256 m²`, Point FOV violation `7.73% -> 1.36%` (`-82%`), Mass in True FOV `15.74% -> 7.51%` (`-52%`). `8.0 s` MDE `7.73 -> 7.02 m` (`PtFOV 13.3% -> 2.1%`). Separate experimental variant `B5_ema60_neg_ev`: MDE `3.829 m`, ES `2.895 m`, NLL `4.862`, PtFOV `1.29%`.
  - **Metrica 3-match zero-shot:** MDE `3.663 -> 3.383 m` (`-0.280 m`, `3/3`), FDE `5.130 -> 4.892 m` (`3/3`), ES `2.781 -> 2.605 m` (`3/3`), Exact NLL `4.688 -> 4.577 nats` (`3/3`), Point FOV violation `7.72% -> 1.21%` (`-84%`), Mass in True FOV `16.07% -> 7.73%`.
- **In-FOV detector miss safety & controls:** Soft `B5_neg_ev` adds only `+0.031 m` MDE / `+0.019 nats` on `in_fov_detector_miss` (`0.446 -> 0.476 m`, `1.521 -> 1.540 nats`), whereas `B5_hard_fov_mask_diag` explodes off-screen NLL (`5.594 nats`) and doubles in-FOV miss error (`0.909 m`, `2.461 nats`). `NC_zero_neg_ev` matches `B5_all_history` bit-for-bit; `NC_shuffled_camera_neg_ev` degrades every metric (`4.360 m` DFL MDE).
- **Ablations A–D & honest failures (`DFL-MAT-J03WMX`):** Smooth across `p_det ∈ [0.50, 0.97]`, robust to severe `3 m / 3°` camera noise when `σ_uv` is widened (overconfident `σ_uv = 0.015` hurts NLL), safe up to `25%` mismatched dropout, and cuts FOV violations `81–91%` across all `4/4` camera policies. Honest degradations: near-boundary in-FOV misses (`<= 3 m`: `+0.143 m` MDE, `+0.069 nats`), near-boundary off-screen slight MDE tick (`+0.053 m` despite `-0.074 nats` NLL gain), and persistent-ID / synthetic-dropout assumptions remain.

## Next Action (Week 6 Start)

Begin Week 6 on `feat/offscreen-research`: relax the persistent `entity_id` assumption via probabilistic re-entry identity association and evaluate end-to-end integration / real broadcast homography error behavior.
