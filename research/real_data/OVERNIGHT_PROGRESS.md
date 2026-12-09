# Overnight Autonomous Research Progress Log

## Current State

- **Git branch:** `feat/offscreen-research`
- **Base branch & commit:** `origin/feat/real-data-foundation` (`aa389dfc5cadd79bf011aa66de38128f907fa005`)
- **Last completed phase:** All Week 0 + Week 1 phases (Phases A–F + Documentation + Independent Self-Review) complete; ready for commit & push.
- **Environment:** `.venv312` (Python 3.12.10, unmodified; zero packages added)
- **Disk space (C:):** `584.64 GB` free / `1021.62 GB` total (`data/external/normalized/` = `1,144.57 MB`)

## Files Added / Changed

- `docs/RESEARCH_ROADMAP.md` (added)
- `docs/DATASET_MANIFEST.md` (updated with verified DFL/IDSSE + Metrica tables & SoccerNet reconciliation note)
- `docs/DATA_SCHEMA.md` (added with canonical schemas, coordinate proof, and actual normalized examples)
- `docs/DATA_FOUNDATION_REPORT.md` (added final Week 0 + Week 1 evidence report)
- `research/real_data/README.md` (reconciled stale SoccerNet `valid.zip` note; documented new adapters & validators)
- `research/real_data/OVERNIGHT_PROGRESS.md` (this progress checkpoint)
- `research/real_data/loaders/common_schema.py` (added)
- `research/real_data/loaders/coordinates.py` (extended with DFL tracking, DFL event, and Metrica transforms; SoccerTrack preserved)
- `research/real_data/loaders/dfl_idsse.py` (added)
- `research/real_data/loaders/metrica.py` (added — supports both `standard_csv` and `fifa_epts`)
- `research/real_data/validation/inspect_dfl.py` (added)
- `research/real_data/validation/inspect_metrica.py` (added)
- `research/real_data/validation/validate_tracking.py` (added)
- `research/real_data/validation/validate_events.py` (added)
- `research/real_data/validation/visualize_sanity.py` (added)
- `research/real_data/evaluation/test_dataset_adapters.py` (added)

## Dataset Acquisition & Normalization Status

| Dataset | Matches | Raw Files | Raw Bytes | Normalized Rows | Normalized Events | Integrity Status |
|---|---:|---:|---:|---:|---:|---|
| DFL / IDSSE (`pysport/idsse-data`) | 7 | 23 | 2,627,510,941 | 23,739,462 | 9,961 | All 23 files verified (7/7 LFS SHA-256 + 23/23 byte sizes); 14/14 tracking & 7/7 event files validated |
| Metrica Sample Data (`metrica-sports/sample-data`) | 3 | 11 | 184,255,854 | 9,888,239 | 7,300 | All 11 files verified (local SHA-256); 6/6 tracking & 3/3 event files validated (incl. Game 3 FIFA/EPTS) |
| SoccerNet GSR 2024 (`valid.zip`) | (val) | pre-existing | 11,169,497,921 | pre-existing | — | Re-verified local existence & exact byte size; untouched |
| SoccerTrack v2 | 0 | 0 | 0 | 0 | 0 | Gated / out of scope; untouched |

## Verification Results

- `pytest -q research/real_data/evaluation/test_foundation.py research/real_data/evaluation/test_dataset_adapters.py` -> **16 passed**
- `validate_tracking.py` -> **20 / 20 period files passed** (`33,627,701` rows, `0` non-finite coords, `0` non-monotonic per-entity frames, `0` cross-match entity ID collisions)
- `validate_events.py` -> **10 / 10 matches passed** (`17,261` events, canonical spatial sync confirmed)
- `visualize_sanity.py` -> **5 sanity plots generated and visually inspected** under `data/external/normalized/verification/`
- `git ls-files data/external` -> empty (zero tracked raw or normalized data)

## Errors / Unresolved Issues

- None blocking Week 2. Noted nuances: (a) HF `pysport/idsse-data` card lists `J03WPF`/`J03WQF` while actual repo files are `J03WQQ`/`J03WR9`; (b) 5 of 7 DFL matches are Fortuna Düsseldorf home matches (and 2. Bundesliga matches omit referee tracking); (c) 15/9,961 DFL events outside tracking spans intentionally carry null `frame_id`.

## Exact Next Action (Week 2 Start)

Begin Week 2 on `feat/offscreen-research`: implement the projective trapezoidal broadcast camera-frustum simulator (`mathcal{V}_t`) and the tuned causal baseline ladder (`Last-Observed`, windowed `Damped-CV`, tuned `OU-Kalman`, `OU-Kalman + FOV complement`, and `Role-Anchored Centroid Voting + FOV`) on the normalized DFL + Metrica data foundation.
