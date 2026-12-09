# GoalX Week 0 + Week 1 Data Foundation Report

## 1. Executive Summary

Week 0 (research branch freeze/setup and documentation reconciliation) and Week 1 (full-pitch dataset acquisition, format inspection, streaming normalization, integrity validation, visual sanity checking, and deterministic unit testing) are **complete** on branch `feat/offscreen-research`.

- **10 complete full-pitch matches** (7 elite Bundesliga 1 & 2 matches from DFL/IDSSE + 3 sample matches from Metrica Sports, including FIFA/EPTS `Sample_Game_3`) were acquired, checksum-verified, and stream-normalized into a single canonical metric schema (**`33,627,701` tracking rows** and **`17,261` parsed event records**: **`17,246` frame-matched events** plus **`15` retained boundary/halftime events** legitimately carrying `frame_id=null`).
- All 20 normalized period tracking files and all 10 normalized event files passed independent streaming integrity checks with **zero schema errors, zero non-finite coordinates, zero non-monotonic per-entity frames, and zero cross-match entity ID collisions**.
- No models were trained, no Week 2 simulator or baselines were built, `.venv312` was not modified, no gated datasets were accessed, and zero raw or normalized dataset files are tracked by Git.

---

## 2. Git Branch and Baseline Commit

- **Working branch:** `feat/offscreen-research`
- **Base branch & SHA:** `origin/feat/real-data-foundation` @ `aa389dfc5cadd79bf011aa66de38128f907fa005`
- **Unchanged protected branches:** `main` (`dc8d866`), `feat/real-data-foundation` (`aa389df`), `codex/windows-portability` (`e0a6199`).

---

## 3. Environment Summary

- **OS / Hardware:** Windows 10, RTX 5060 Laptop GPU (8 GB VRAM), 16 GB RAM, 1 TB SSD.
- **Python environment:** `.venv312` (`Python 3.12.10`, unmodified; PyTorch `2.11.0+cu128`, NumPy, Pandas, SciPy, Matplotlib, OpenCV, pytest, `huggingface_hub`). All new adapters use Python standard-library streaming parsers (`xml.etree.ElementTree.iterparse`, `csv`, `gzip`, `json`) plus NumPy — zero new packages installed.
- **Disk space:** `588.86 GB` free before downloads; `584.64 GB` free after acquiring raw DFL (`2.63 GB`), Metrica (`0.18 GB`), and generating compressed canonical outputs (`1.14 GB` under `data/external/normalized/`).

---

## 4. Dataset Acquisition Table

| Dataset | Source | Matches | Files | Total Bytes | Integrity Status |
|---|---|---:|---:|---:|---|
| **DFL / IDSSE** | `pysport/idsse-data` (`a715a38dfbaf5f58e431727c2b78d174101a703c`) | 7 | 23 | 2,627,510,941 | **All 23 verified:** 7/7 tracking XMLs match Hub LFS SHA-256; 23/23 match exact remote byte sizes; local SHA-256 recorded. |
| **Metrica Sample Data** | `metrica-sports/sample-data` (`e706dd506b360d69d9d123d5b8026e7294b13996`) | 3 | 11 | 184,255,854 | **All 11 verified:** clean shallow Git clone; local SHA-256 recorded. |
| **SoccerNet GSR 2024 (pre-existing)** | `data/external/soccernet-gsr-2024/valid.zip` | (val split) | 1 archive + sample | 11,169,497,921 | Re-verified local existence & exact byte size matching prior LFS SHA-256 record (`d60e517e...`). |
| **SoccerTrack v2** | `atomscott/soccertrack-v2` (gated) | 0 | 0 | 0 | Out of scope; untouched. |

---

## 5. Data Integrity and Hashes

Machine-readable SHA-256 manifests for every acquired DFL and Metrica file are saved in `data/external/normalized/verification/acquisition_checksums.json` and tabulated in `docs/DATASET_MANIFEST.md`.

- **DFL tracking LFS SHA-256 verification:** 7/7 matches (`J03WMX`, `J03WN1`, `J03WOH`, `J03WOY`, `J03WPY`, `J03WQQ`, `J03WR9`) matched Hub LFS SHA-256 exactly.
- **Documentation mismatch caught:** The Hugging Face `pysport/idsse-data` README lists `J03WPF` and `J03WQF`, whereas the actual repository files are **`DFL-MAT-J03WQQ`** and **`DFL-MAT-J03WR9`**.
- **SoccerNet documentation reconciled:** Corrected stale statement in `research/real_data/README.md` that claimed `valid.zip` was not downloaded.

---

## 6. Formats Discovered

1. **DFL / IDSSE (Sportec Solutions XML, 7 matches):**
   - `DFL_02_01_matchinformation_*.xml`: Competition, pitch size (`105.00 × 68.00 m` for all 7 matches), teams, lineups, player `ShirtNumber`/`PlayingPosition` (`TW` = goalkeeper), and referee roster.
   - `DFL_04_03_positions_raw_observed_*.xml`: Entity-major `<FrameSet>` blocks per `GameSection` (`firstHalf`, `secondHalf`), 25.0 fps, UTC timestamps `T`, frame numbers `N` (`10000..` in P1, `100000..` in P2), centre-origin `(X, Y)` in metres, speed `S` in **km/h** (empirically verified: median ratio `3.581` vs finite-diff m/s), plus ball `Z`, `BallPossession`, and `BallStatus`.
   - `DFL_03_02_events_raw_*.xml`: Action events with local timezone `EventTime` (`+02:00`), bottom-left `(X-Position, Y-Position)` in metres, non-chronological XML order in places, and 52–108 `<Delete/>` deletion records per match.
2. **Metrica `Sample_Game_1` & `Sample_Game_2` (`standard_csv`):**
   - Paired Home/Away wide CSVs with 3-row headers (`Period, Frame, Time [s], Player..., Ball`), 25.0 fps, normalized `[0, 1] × [0, 1]` top-left coordinates (`105 × 68 m`), exact 1-to-1 frame/ball alignment between Home and Away files (`frame_diff=0`, `ball_diff=0`), no declared goalkeeper/tactical roles, and `RawEventsData.csv`.
3. **Metrica `Sample_Game_3` (`fifa_epts`):**
   - `Sample_Game_3_metadata.xml` (`FieldSize=105×68`, `FrameRate=25`, period frame bounds, player `position_type` including `Goalkeeper`, `<PlayerChannels>`, and substitution-window `<DataFormatSpecifications>`), colon/semicolon-delimited `Sample_Game_3_tracking.txt`, and `Sample_Game_3_events.json`. Fully implemented and verified.

---

## 7. Match-Level Statistics

### DFL / IDSSE (All 7 Matches, 25.0 fps, `105.0 × 68.0 m`)

| Match ID | Competition | Fixture | P1 Frames (s) | P2 Frames (s) | Tracking Rows | Entities (`GK/Pl/Ref/Ball`) | Events (`Synced / Del`) |
|---|---|---|---:|---:|---:|---|---:|
| `DFL-MAT-J03WMX` | Bundesliga | 1. FC Köln vs FC Bayern München | 70,708 (2,828.3) | 75,259 (3,010.3) | 3,795,142 | 2 / 30 / 3 / 1 | 1,607 (`1,606` / 108) |
| `DFL-MAT-J03WN1` | Bundesliga | VfL Bochum 1848 vs Bayer 04 Leverkusen | 69,288 (2,771.5) | 72,273 (2,890.9) | 3,549,641 | 2 / 27 / 3 / 1 | 1,280 (`1,279` / 83) |
| `DFL-MAT-J03WOH` | 2. Bundesliga | Fortuna Düsseldorf vs SSV Jahn Regensburg | 69,424 (2,776.9) | 67,790 (2,711.6) | 3,155,922 | 2 / 30 / 0 / 1 | 1,337 (`1,336` / 52) |
| `DFL-MAT-J03WOY` | 2. Bundesliga | Fortuna Düsseldorf vs F.C. Hansa Rostock | 69,111 (2,764.4) | 73,425 (2,937.0) | 3,278,328 | 2 / 30 / 0 / 1 | 1,414 (`1,410` / 75) |
| `DFL-MAT-J03WPY` | 2. Bundesliga | Fortuna Düsseldorf vs 1. FC Nürnberg | 69,131 (2,765.2) | 77,080 (3,083.2) | 3,362,853 | 2 / 29 / 0 / 1 | 1,444 (`1,442` / 60) |
| `DFL-MAT-J03WQQ` | 2. Bundesliga | Fortuna Düsseldorf vs FC St. Pauli | 69,204 (2,768.1) | 73,141 (2,925.6) | 3,220,946 | 2 / 29 / 0 / 1 | 1,506 (`1,504` / 80) |
| `DFL-MAT-J03WR9` | 2. Bundesliga | Fortuna Düsseldorf vs 1. FC Kaiserslautern | 68,354 (2,734.1) | 78,456 (3,138.2) | 3,376,630 | 2 / 29 / 0 / 1 | 1,373 (`1,369` / 79) |

*Notable structural finding:* All five 2. Bundesliga matches are **Fortuna Düsseldorf home matches** and omit referee tracking; only the two 1. Bundesliga matches track the 3 match officials. Week 2–4 cross-validation splits must account for Fortuna Düsseldorf appearing in 5 of 7 DFL matches.

### Metrica Sports Sample Data (All 3 Matches, 25.0 fps, `105.0 × 68.0 m`)

| Match ID | Format | P1 Frames (s) | P2 Frames (s) | Tracking Rows | Ball Obs / Missing | Entities (`GK/Pl/Ball`) | Events (Synced) |
|---|---|---:|---:|---:|---:|---|---:|
| `Sample_Game_1` | `standard_csv` | 71,268 (2,850.7) | 73,738 (2,949.5) | 3,335,144 | 88,251 / 56,755 | 0* / 28 / 1 | 1,745 (`1,745`) |
| `Sample_Game_2` | `standard_csv` | 67,941 (2,717.6) | 73,215 (2,928.6) | 3,246,592 | 83,272 / 57,884 | 0* / 26 / 1 | 1,935 (`1,935`) |
| `Sample_Game_3` | `fifa_epts` | 69,661 (2,786.4) | 74,100 (2,964.0) | 3,306,503 | 97,436 / 46,325 | 2 / 33 / 1 | 3,620 (`3,620`) |

*\*Standard CSV headers do not declare goalkeeper/tactical roles, so all athletes are preserved as `player` with `role=""` rather than guessed.*

---

## 8. Coordinate-System Findings

Empirically proved via Left-Back / Right-Back / Goalkeeper side checks and event-vs-tracking cross-checks (full proof in `docs/DATA_SCHEMA.md`):

- **DFL tracking** is centre-origin metres with `+Y` pointing **upward** (top touchline); converting to GoalX top-left canonical metres requires a **Y-axis flip** (`x_m = X + 52.5`, `y_m = 34.0 - Y`).
- **DFL events** are bottom-left-origin metres with `+Y` pointing **upward**; converting to GoalX canonical metres requires `x_m = X_ev`, `y_m = 68.0 - Y_ev`.
- **Metrica (both standard CSV and FIFA/EPTS)** is top-left normalized `[0, 1] × [0, 1]` with `+Y` pointing **downward**; converting to GoalX canonical metres requires scaling only (`x_m = x * 105.0`, `y_m = y * 68.0`), with **zero reflection**.
- **DFL speed attribute `S`** is in **km/h** (not m/s), converted via `S / 3.6`.

---

## 9. Normalization Implementation

Implemented modular, stdlib-streaming code under `research/real_data/`:

- `loaders/common_schema.py`: `TRACKING_FIELDS` (25 cols), `EVENT_FIELDS` (16 cols), `VALID_ENTITY_TYPES`, namespaced ID helpers, `StreamingCSVWriter` (`.csv` & `.csv.gz`).
- `loaders/coordinates.py`: Explicit invertible transforms & `TRANSFORM_SPECS` for DFL tracking, DFL events, and Metrica, preserving full backward compatibility with `soccertrack_to_goalx`.
- `loaders/dfl_idsse.py`: Streaming `ET.iterparse` two-pass adapter with `elem.clear()`, UTC epoch alignment, `<Delete>` filtering, and per-match `integrity_report.json`.
- `loaders/metrica.py`: Streaming lockstep CSV adapter (`Sample_Game_1`, `Sample_Game_2`) + streaming FIFA/EPTS XML+TXT+JSON adapter (`Sample_Game_3`), preserving missing ball frames explicitly (`is_observed=false`).
- `validation/inspect_dfl.py`, `inspect_metrica.py`, `validate_tracking.py`, `validate_events.py`, `visualize_sanity.py`.

---

## 10. Visualization Evidence

Five sanity-check plots were generated under `data/external/normalized/verification/` (Git-ignored) and visually inspected:

1. `sanity_dfl_j03wmx_snapshot.png`: Frame `10529` (`t=21.16 s`, 26 observed entities) — confirms Bayern (`TW` left, `LV` top, `RV` bottom), Köln (`TW` right, `RV` top, `LV` bottom), 2 assistant referees on touchlines (`y ≈ 0` and `y ≈ 68`), main referee, and ball.
2. `sanity_dfl_j03wmx_trajectories.png`: 20-second trajectories (`frames 10500–11000`) — smooth player/ball paths with zero positional explosions.
3. `sanity_metrica_g1_snapshot.png`: Frame `500` (`t=19.96 s`, 23 entities) — clean Home/Away/Ball separation on `105 × 68 m`.
4. `sanity_metrica_g1_trajectories.png`: 20-second trajectories (`frames 1–500`) — smooth player runs and linear ball passes.
5. `sanity_metrica_g3_snapshot.png`: Kickoff frame `361` (`t=14.40 s`, 23 entities) — confirms FIFA/EPTS `Goalkeeper`, `Left Back` / `Right Back` orientation identical to DFL, and ball centred at `(52.5, 34.0)`.

---

## 11. Automated Verification Results

- **Unit & adapter test suite:** `.\.venv312\Scripts\python.exe -m pytest -q research/real_data/evaluation/test_foundation.py research/real_data/evaluation/test_dataset_adapters.py` $\rightarrow$ **16 passed in 0.83s**.
- **Streaming tracking validation (`validate_tracking.py`):** **20 / 20 period files passed** (`33,627,701` rows validated, `0` non-finite coords, `0` non-monotonic per-entity frames, `0` cross-match entity ID collisions; `0` rows >5 m outside pitch in DFL, `87` / `9.89M` = `0.00088%` in Metrica).
- **Event & sync validation (`validate_events.py`):** **10 / 10 matches passed** (`17,261` events validated; median player-to-event spatial distance `0.95–3.74 m` in DFL due to human event-coding latency, `0.28–0.43 m` in Metrica Games 1–2, and `0.000 m` in Metrica Game 3).
- **Git cleanliness:** Zero tracked files under `data/external/`.

---

## 12. Remaining Issues & Known Nuances

1. **DFL event-to-tracking time offset:** 15 of 9,961 DFL events (`0.15%`, mostly pre-kickoff/post-whistle administrative events) fall outside tracking half boundaries and intentionally carry empty `frame_id`.
2. **DFL entity-major ordering:** Normalized DFL tracking CSVs preserve Sportec's entity-major ordering to enable single-pass constant-RAM streaming. Week 2 frame-level loaders should either sort/index per period into compact 5 Hz NumPy/Parquet tensors or load one half at a time.
3. **Team overlap in DFL:** Fortuna Düsseldorf appears in 5 of the 7 DFL matches; Week 2–4 evaluation protocols should report both Leave-One-Match-Out and zero-shot Metrica generalization.
4. **SoccerTrack v2 & WorldPose:** Remain conditional Tier-A sources (not downloaded; gated).

---

## 13. What Can Begin in Week 2

Week 2 can start immediately on this verified 10-match full-pitch foundation:
1. Build a **projective trapezoidal broadcast camera-frustum simulator** $\mathcal{V}_t$ (ball-following with lag/zoom, calibrated against broadcast visibility geometry) replacing the rectangular prototype in `research/real_data/visibility/mask.py`.
2. Fix and tune the **causal baseline ladder** (`Last-Observed`, windowed `Damped-CV`, properly tuned `OU-Kalman`, `OU-Kalman + FOV-complement truncation`, and training-free `Role-Anchored Centroid Voting + FOV`) evaluated with proper probabilistic scoring rules (NLL, Energy Score/CRPS, HDR coverage, FOV violation rate, MDE/FDE) under strict Leave-One-Match-Out splits.

---

## 14. Exact Commands to Reproduce

```powershell
# 1. Acquire DFL/IDSSE (7 matches, 2.63 GB) and Metrica Sample Data (3 matches, 184 MB)
.\.venv312\Scripts\hf.exe download pysport/idsse-data --repo-type dataset --local-dir data/external/dfl-idsse --max-workers 4
git clone --depth 1 https://github.com/metrica-sports/sample-data.git data/external/metrica-sample-data

# 2. Stream-normalize all 7 DFL matches and all 3 Metrica games (emits schema v1.1 with DFL ball attributes)
.\.venv312\Scripts\python.exe research/real_data/validation/inspect_dfl.py --raw-dir data/external/dfl-idsse --out-dir data/external/normalized
.\.venv312\Scripts\python.exe research/real_data/validation/inspect_metrica.py --raw-dir data/external/metrica-sample-data --out-dir data/external/normalized

# 3. Validate all 20 tracking files, all 10 event files, and generate visual sanity checks
.\.venv312\Scripts\python.exe research/real_data/validation/validate_tracking.py --normalized-root data/external/normalized --out data/external/normalized/verification/tracking_validation.json
.\.venv312\Scripts\python.exe research/real_data/validation/validate_events.py --normalized-root data/external/normalized --out data/external/normalized/verification/events_validation.json
.\.venv312\Scripts\python.exe research/real_data/validation/visualize_sanity.py --normalized-root data/external/normalized --out-dir data/external/normalized/verification

# 4. Run automated research unit tests and Git hygiene checks
.\.venv312\Scripts\python.exe -m pytest -q research/real_data/evaluation/test_foundation.py research/real_data/evaluation/test_dataset_adapters.py research/real_data/evaluation/test_validation_hardening.py
git ls-files data/external
git diff --check
```

## 15. Week 1 QA Closure & Hardening Addendum

Following independent QA review of commit `f389a6c`, targeted validator, parser, schema, and roadmap hardening was completed while keeping all raw and previously normalized data files on disk untouched:

1. **Hardened event validation (`validate_events.py`):**
   - Now verifies every event row's schema, row width, required identifiers, finite paired coordinates, bounds (`±10 m` margin), within-period monotonicity, **every non-null `frame_id`** against an actual tracking frame in the same match and period, and **every matched timestamp delta** against `max_sync_tolerance_s = 0.04 s`, strictly separating `hard_failures` from `warnings` while keeping spatial distances purely diagnostic across all periods.
   - **Full 10-match re-validation result:** **10 / 10 matches passed** (`hard_failures=[]` on all 10 matches; `17,261` total events, `17,246` frame-synced = `99.91%`, `max_abs_time_delta_s = 0.020 s` across all 7 DFL matches and `0.000 s` across all 3 Metrica matches).
   - **All 15 unsynced DFL events classified (`0` `in_span_unmatched`):** 10 pre-tracking `KickOff` events (`-1.61 s` to `-0.31 s`), 1 pre-tracking P2 `Play` pass (`J03WOY`, `-0.335 s`), 1 post-tracking `FinalWhistle` (`J03WN1`, `+3.80 s` past P2 end), and 3 halftime `Substitution` events (`J03WOY` × 1, `J03WR9` × 2, `period=""`). All 15 are retained legitimately with `frame_id=null`.

2. **Hardened tracking validation (`validate_tracking.py`) & 87 Metrica >5 m OOB audit:**
   - Now enforces exact row width, exact `"true"`/`"false"` `is_observed` tokens, non-empty required fields, strict observed-vs-position consistency, finite optional kinematics and non-negative speed, gross `>50 m` OOB hard failure, and non-fatal warnings for `>5 m` run-off and `>14 m/s` player speed spikes.
   - **Full 20-file re-validation result:** **20 / 20 period files passed** (`33,627,701` rows, `0` hard failures, `0` cross-match entity ID collisions). DFL had `0` `>5 m` OOB rows and `0` `>14 m/s` player speeds; Metrica had `87` `>5 m` OOB rows and `1,630` raw finite-difference player speed spikes (`>14 m/s`, ~0.017% of player rows, preserved verbatim).
   - **Breakdown of the 87 Metrica >5 m OOB rows (all original values preserved):**
     - `Sample_Game_1` P1 (`9` rows, `ball`): `x_m = 110.04–111.30`, speed `9.61–9.96 m/s` — **plausible out-of-play ball run-off** behind right goal line before dead-ball NaN.
     - `Sample_Game_2` P1 (`64` rows: `Player5` = 47, `Player1` = 17): `x_m = 110.01–110.25`, walking speed `0.70–0.97 m/s` — **plausible player run-off / celebration** behind right goal line.
     - `Sample_Game_2` P2 (`11` rows: `Player10` = 11): `x_m = 110.01–110.06`, walking speed `0.78–1.42 m/s` — **plausible player run-off** behind right goal line.
     - `Sample_Game_3` P2 (`3` rows: `P3573` = 3, frames `102261–102263`): `y_m = -5.18..-5.30`, **initial frame speed spike `25.60 m/s`** — **likely optical tracking glitch / substitution-area noise**.

3. **Hardened Metrica stream parsers (`metrica.py`):**
   - Replaced silent `zip()` in `_normalize_standard_csv` with `itertools.zip_longest()` raising `ValueError` on unequal Home/Away row counts; added explicit `len(player_tokens) != len(slot_pids)` check in `_normalize_fifa_epts`.
   - Verified real Metrica source files have zero length defects (`Sample_Game_1`: `145,009 == 145,009`; `Sample_Game_2`: `141,159 == 141,159`; `Sample_Game_3`: `143,761` lines, `0` slot/token mismatches) and verified Metrica standard CSV native `Time [s]` matches `(frame_id - period_start_frame) / 25.0` with exact `0.000000000 s` maximum residual across all `286,162` rows (`0` frame gaps), so existing normalized files required no rewrite.

4. **DFL ball attributes preserved as source-native fields in canonical schema v1.2 (`common_schema.py`, `dfl_idsse.py`, `metrica.py`):**
   - Verified across all `1,002,644` DFL ball frames in 7 matches: `Z` (`0.000–26.810`, `0` negative), `BallStatus` (`"1"`: `553,105`; `"0"`: `449,539` — active/inactive per Bassek et al., 2025), and `BallPossession` (`"1"`: `511,154`; `"2"`: `491,490` — home/away team per Bassek et al., 2025).
   - Because neither local XML metadata nor Bassek et al. (2025) explicitly states a formal unit for `Z`, it is preserved verbatim as **`z_native`** (unit explicitly documented as unspecified, never assumed to be metres or used in Week 2 baselines) alongside `ball_status` and `ball_possession` in `TRACKING_FIELDS` (v1.2, 28 columns; `null` for non-ball entities and Metrica). Existing on-disk normalized files under `data/external/normalized/` remain untouched at v1.0 (`25` columns).

5. **Roadmap alignment (`docs/RESEARCH_ROADMAP.md`):**
   - Aligned Weeks 0–6 to the agreed sequence (making Week 5 neural learning explicitly conditional on Week 4 training-free baseline gaps) and added the Fortuna Düsseldorf grouped team-held-out evaluation plan alongside LOMO and zero-shot Metrica.

6. **Expanded automated test suite:**
   - Added `research/real_data/evaluation/test_validation_hardening.py` (10 targeted QA tests).
   - Research suite (`test_foundation.py`, `test_dataset_adapters.py`, `test_validation_hardening.py`): **26 passed in 1.66 s**.
   - Full repository suite (`tests/` + `research/real_data/evaluation/`, with `YOLO_CONFIG_DIR` set to `%TEMP%` and system `powershell.exe` on PATH): **40 / 40 passed** (`39 passed` in combined run + `1 passed` for `test_full_synthetic_powershell_orchestrator` when bypassing the sandbox-restricted WindowsApps `pwsh` alias).
