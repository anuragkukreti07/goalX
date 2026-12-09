# Overnight Autonomous Research Progress Log

## Current State

- **Git branch:** `feat/offscreen-research`
- **Base branch & commit:** `origin/feat/real-data-foundation` (`aa389dfc5cadd79bf011aa66de38128f907fa005`)
- **Previous foundation commit:** `f389a6ce5362435d2ab4ee1b45bfa6fda572bbe6`
- **Last completed phase:** Week 0 + Week 1 Data Foundation + Week 1 QA Closure & Hardening (all validators hardened, Metrica stream truncation eliminated, DFL ball attributes added to v1.1 schema, roadmap aligned, all 40 repo tests verified).
- **Environment:** `.venv312` (Python 3.12.10, unmodified; zero packages added)
- **Disk space (C:):** `584.64 GB` free / `1021.62 GB` total (raw & normalized data untouched)

## Files Changed in Week 1 QA Closure

- `research/real_data/loaders/common_schema.py` — added optional v1.1 ball fields (`z_m`, `ball_status`, `ball_possession`) while preserving `BASE_TRACKING_FIELDS` (25 cols).
- `research/real_data/loaders/dfl_idsse.py` — preserves verified DFL `Z`, `BallStatus`, `BallPossession` on ball rows.
- `research/real_data/loaders/metrica.py` — emits null optional ball fields; replaced silent `zip()` with `itertools.zip_longest()` row-count check and added explicit EPTS slot/token length check.
- `research/real_data/validation/validate_events.py` — validates every event record, checks every non-null `frame_id` against same-match/period tracking frames, verifies `max_abs_time_delta_s <= 0.04 s`, classifies unsynced boundary/halftime events cleanly, separates `hard_failures` from `warnings`, keeps spatial distances diagnostic across all periods.
- `research/real_data/validation/validate_tracking.py` — enforces row width, exact `"true"`/`"false"` `is_observed`, required identifiers, observed/position consistency, finite kinematics, non-negative speed, gross `>50 m` OOB hard failure, and non-fatal warnings for `>5 m` run-off and `>14 m/s` speeds.
- `research/real_data/evaluation/test_dataset_adapters.py` — updated for v1.1 DFL ball attributes and diagnostic event sync field.
- `research/real_data/evaluation/test_validation_hardening.py` — added 10 targeted QA tests covering every hardened validator and parser invariant.
- `docs/RESEARCH_ROADMAP.md` — aligned Weeks 0–6 sequence, explicit conditional Week 5 neural model, and Fortuna Düsseldorf grouped team-held-out evaluation plan.
- `docs/DATA_SCHEMA.md`, `docs/DATASET_MANIFEST.md`, `docs/DATA_FOUNDATION_REPORT.md` — updated with v1.1 ball schema, 87 Metrica OOB diagnosis, 15 unsynced DFL event breakdown, and QA verification results.

## Verification Results (Week 1 QA Closure)

- Research test suite (`test_foundation.py`, `test_dataset_adapters.py`, `test_validation_hardening.py`): **26 passed in 1.66 s**.
- Full repository suite (`tests/` + `research/real_data/evaluation/`): **40 / 40 passed** (`39 passed` in combined run + `1 passed` for `test_full_synthetic_powershell_orchestrator` using system `powershell.exe` outside the sandbox-restricted WindowsApps `pwsh` alias).
- Hardened `validate_events.py` across all 10 normalized matches: **10 / 10 passed** (`17,261` events, `17,246` synced = `99.91%`, `max_dt = 0.020 s` DFL / `0.000 s` Metrica, `0` hard failures, all 15 unsynced DFL events classified as legitimate boundary/halftime records).
- Hardened `validate_tracking.py` across all 20 normalized period files: **20 / 20 passed** (`33,627,701` rows, `0` hard failures, `0` cross-match entity ID collisions; `87` Metrica `>5 m` OOB rows audited and preserved).
- `git ls-files data/external` -> empty; `git diff --check` -> clean.

## Next Action (Week 2 Start)

Begin Week 2 on `feat/offscreen-research`: implement the projective trapezoidal broadcast camera-frustum simulator ($\mathcal{V}_t$) and corrected kinematic/geometric training-free baselines (`Last-Observed`, windowed `Damped-CV`, tuned `OU-Kalman`, and `OU-Kalman + FOV-complement truncation`). Note: existing on-disk normalized files remain at v1.0 (25 columns); re-run `inspect_dfl.py` before Week 4 if ball `z_m` / `ball_status` / `ball_possession` columns are needed on disk.
