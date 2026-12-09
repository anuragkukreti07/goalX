# GoalX Canonical Full-Pitch Data Schema

This document specifies the normalized tracking and event data contract implemented in `research/real_data/loaders/common_schema.py`, `coordinates.py`, `dfl_idsse.py`, and `metrica.py`.

All normalized outputs are stored under `data/external/normalized/<dataset>/<match_id>/` (Git-ignored) as gzipped streaming CSVs (`tracking_p1.csv.gz`, `tracking_p2.csv.gz`, `events.csv.gz`) accompanied by `integrity_report.json`.

---

## 1. Canonical Pitch Coordinate Convention

- **Units:** Metres (`m`).
- **Pitch rectangle:** `[0, pitch_length_m] × [0, pitch_width_m]` (`105.00 m × 68.00 m` verified in all 7 DFL matches and all 3 Metrica games).
- **Origin:** Top-left corner `(0.0, 0.0)` as viewed in standard top-down pitch display.
- **Axis directions:**
  - `+x` (`x_m`): left goal line (`0.0`) toward right goal line (`pitch_length_m`).
  - `+y` (`y_m`): upper/top touchline (`0.0`) toward lower/bottom touchline (`pitch_width_m`).
- **Base-storage invariance:** Base stored coordinates are **not** attack-direction normalized across periods. Teams switch ends naturally between Period 1 and Period 2. Any attack-normalized tactical view must be computed downstream as an explicit derived transform.

### Verified Native-to-Canonical Transforms (`research/real_data/loaders/coordinates.py`)

| Transform ID | Source Dataset / Modality | Native Origin & Units | Native Axis Directions | Reflection | Forward Formula | Inverse Formula |
|---|---|---|---|---|---|---|
| `dfl_center_y_up_to_goalx_top_left_m` | DFL/IDSSE tracking XML | Pitch centre `(0, 0)`, metres | `+X` right, `+Y` up (top touchline) | **Y-axis flip** | `x_m = native_x + L/2`, `y_m = W/2 - native_y` | `native_x = x_m - L/2`, `native_y = W/2 - y_m` |
| `dfl_bottom_left_y_up_to_goalx_top_left_m` | DFL/IDSSE events XML | Bottom-left `(0, 0)`, metres | `+X` right, `+Y` up (top touchline) | **Y-axis flip** | `x_m = native_x`, `y_m = W - native_y` | `native_x = x_m`, `native_y = W - y_m` |
| `metrica_top_left_norm_to_goalx_top_left_m` | Metrica CSV & FIFA/EPTS tracking & events | Top-left `(0, 0)`, normalized `[0, 1]` | `+X` right, `+Y` down (bottom touchline) | **None** | `x_m = native_x * L`, `y_m = native_y * W` | `native_x = x_m / L`, `native_y = y_m / W` |

**Empirical Axis-Orientation Proof (from actual files):**
- **DFL (`J03WMX`, Period 1):** Bayern GK (`TW`, Y. Sommer) mean `X = -39.69 m` (defends left, attacks `+X`). Bayern Left-Back (`LV`, N. Mazraoui) mean `Y = +16.22 m`; Bayern Right-Back (`RV`, B. Pavard) mean `Y = -17.78 m`. Köln defends right (`TW` M. Schwäbe `+37.76 m`, attacks `-X`): Köln `RV` B. Schmitz mean `Y = +19.01 m`; Köln `LV` J. Hector mean `Y = -18.07 m`. Thus DFL native `+Y` points toward the top touchline, requiring `y_m = W/2 - native_y` for canonical top-left storage. DFL events (`X-Position`, `Y-Position`) satisfy `X_event ≈ X_track + 52.5` and `Y_event ≈ Y_track + 34.0`, proving bottom-left `+Y` up and requiring `y_m = W - native_y`.
- **Metrica (`Sample_Game_3`, Period 1):** `FIFATMB` GK mean `x = 0.068` (attacks `+X`): `Left Back` mean `y = 0.176` (top touchline), `Right Back` mean `y = 0.791` (bottom touchline). `FIFATMA` GK mean `x = 0.900` (attacks `-X`): `Right Back` mean `y = 0.200`, `Left Back` mean `y = 0.781`. Thus Metrica `+Y` already points downward, matching GoalX canonical orientation without reflection.

---

## 2. Tracking Schema (`TRACKING_FIELDS`, v1.2)

One row per entity per frame (28 columns: 25 base columns `BASE_TRACKING_FIELDS` + 3 optional source-native ball columns `OPTIONAL_BALL_FIELDS`). Empty CSV fields represent `null` / unavailable values. Validators accept both v1.2 (28 columns) and legacy v1.0 (25 columns, emitting a non-fatal schema-version warning) while enforcing exact row width on every row.

| Column | Type | Description |
|---|---|---|
| `dataset` | string | Dataset identifier (`dfl_idsse`, `metrica`). |
| `match_id` | string | Source match identifier (`DFL-MAT-J03WMX`, `Sample_Game_1`, etc.). |
| `period` | int | Match period (`1` = first half, `2` = second half, `3`/`4` = extra time if present). |
| `frame_id` | int | Native integer frame index from the source file (preserved without re-indexing). |
| `timestamp_s` | float | Period-relative elapsed seconds starting at `0.0000` at each period's first tracking frame. |
| `fps` | float | Nominal period sampling rate in Hz (`25.00` verified across all DFL and Metrica matches). |
| `entity_id` | string | Collision-free namespaced entity ID: `<dataset>:<match_id>:<entity_type>:<raw_id>`. |
| `entity_type` | enum | One of `player`, `goalkeeper`, `referee`, `ball`, `other`. |
| `team_id` | string/null | Namespaced team ID `<dataset>:<match_id>:team:<raw_team_id>`; empty for `ball` and `referee`. |
| `role` | string/null | Source-declared role only (DFL `PlayingPosition` / referee `Role`, Metrica Game 3 `position_type`); empty when undeclared (Metrica Games 1–2). Never invented. |
| `jersey_number` | string/null | Source shirt number when declared; empty for ball/referees. |
| `native_x`, `native_y` | float/null | Unmodified source coordinates preserved verbatim. |
| `native_unit` | string | Source coordinate unit (`m` or `normalized_pitch`). |
| `native_coordinate_system` | string | Explicit native coordinate system tag (`dfl_center_y_up_m`, `metrica_top_left_norm`). |
| `x_m`, `y_m` | float/null | Canonical GoalX top-left coordinates in metres. |
| `pitch_length_m`, `pitch_width_m` | float | Match pitch dimensions from metadata (`105.00`, `68.00`). |
| `speed_mps` | float/null | Speed in m/s. For DFL: native attribute `S` (empirically verified km/h, median ratio `3.581` vs finite-diff m/s) divided by `3.6`. For Metrica: causal finite-difference speed on contiguous frames. |
| `vx_mps`, `vy_mps` | float/null | Causal canonical velocity `(x_m[t] - x_m[t-1]) / dt` computed strictly across contiguous frames (`frame_id == prev + 1`); empty on first frame or after any frame gap. |
| `is_observed` | bool | `"true"` when finite coordinates are present in source; `"false"` for explicitly missing records (e.g., NaN ball in Metrica). |
| `source_record_id` | string | Traceable source key (`<raw_entity>:<frame_id>`). |
| `coordinate_transform_id` | string | Exact transform identifier from `coordinates.py`. |
| `z_native` | float/null | Optional source-native ball elevation attribute (`DFL` native `Z`, present on 100% of `1,002,644` DFL ball frames; observed range `0.000–26.810`). **Unit status: unspecified in authoritative source documentation** (neither local XML headers nor Bassek et al., 2025 explicitly state a formal unit for `Z`; therefore preserved verbatim as `z_native`, never assumed to be metres and excluded from Week 2 physics). Empty for non-ball entities and for `Metrica`. |
| `ball_status` | string/null | Optional native categorical ball-status code (`DFL` native `BallStatus`: `"1"` = active/in-play, `"0"` = inactive/dead per Bassek et al., 2025; present on 100% of DFL ball frames; empirical cross-check on `J03WMX` P1 shows `512/518` = `98.8%` of `Play` events at `"1"`). Preserved verbatim as `"1"`/`"0"`; empty for non-ball and `Metrica`. |
| `ball_possession` | string/null | Optional native categorical team-possession code (`DFL` native `BallPossession`: `"1"` = Home team, `"2"` = Away/Guest team per Bassek et al., 2025; present on 100% of DFL ball frames; empirical cross-check on `J03WMX` P1 `Play` events shows `"1"` matches Home team `90.0%` and `"2"` matches Guest team `94.2%`). Preserved verbatim as `"1"`/`"2"`; empty for non-ball and `Metrica`. |

### Optional Ball-Field Availability by Dataset

| Dataset | `z_native` | `ball_status` | `ball_possession` |
|---|---|---|---|
| **DFL / IDSSE** | Yes (100% of ball frames; unit unspecified) | Yes (100% of ball frames; `"1"` / `"0"`) | Yes (100% of ball frames; `"1"` / `"2"`) |
| **Metrica (CSV & EPTS)** | No (`null`) | No (`null`) | No (`null`) |
| **SoccerNet GSR 2024** | No (`null`) | No (`null`) | No (`null`) |

### Native Clock Audit (Metrica Standard CSV vs. FIFA/EPTS)

- **Metrica `Sample_Game_1` & `Sample_Game_2` (`standard_csv`):** Direct audit of all `145,006` rows (Game 1) and `141,156` rows (Game 2) across both Home and Away CSVs confirmed `0` frame gaps and exact **`0.000000000 s`** residual between per-period native `Time [s]` deltas (`Time[s] - Time_period_start[s]`) and frame-derived `(frame_id - period_start_frame) / 25.0`. `_normalize_standard_csv` explicitly validates this clock identity (`tolerance = 1e-3 s`) and raises `ValueError` on inconsistent clocks.
- **Metrica `Sample_Game_3` (`fifa_epts`):** `Sample_Game_3_tracking.txt` records integer `frameCount` without per-frame wall-clock timestamps; `Sample_Game_3_metadata.xml` supplies `<FrameRate>25</FrameRate>`, `<Session><Start>2019-02-21T03:30:07.000Z</Start>`, and explicit period frame bounds (`1..69661` and `69662..143761`). Canonical period-relative `timestamp_s` is computed as `(frame_id - period_start_frame) / 25.0`, matching `Sample_Game_3_events.json` (`frame` and `time = frame / 25.0`).

---

## 3. Event Schema (`EVENT_FIELDS`)

Stored separately from tracking (`events.csv.gz`, 16 columns), sorted chronologically by `(period, timestamp_s, source_event_id)`.

| Column | Type | Description |
|---|---|---|
| `dataset`, `match_id` | string | Dataset and match identifiers. |
| `event_id` | string | Namespaced event ID: `<dataset>:<match_id>:event:<source_event_id>`. |
| `period` | int/null | Match period inferred from source metadata or tracking UTC span. |
| `timestamp_s` | float/null | Period-relative elapsed seconds aligned to the tracking clock. |
| `frame_id` | int/null | Matched tracking frame ID. Assigned only when synchronization is established (DFL: nearest tracking UTC frame within `<= 0.04 s`; Metrica: exact `Start Frame` present in tracking). Left empty otherwise. |
| `event_type`, `event_subtype` | string/null | Source event type and subtype tags. |
| `team_id`, `player_id` | string/null | Namespaced team and acting-player entity IDs matching `tracking_p*.csv.gz`. |
| `start_x_m`, `start_y_m` | float/null | Canonical start/action coordinates in metres when provided by source. |
| `end_x_m`, `end_y_m` | float/null | Canonical end coordinates in metres when explicitly provided (populated in Metrica; empty in DFL where XML does not carry pass-destination coordinates). |
| `source_event_id`, `source_record_id` | string | Source event ID and file-level provenance key. |

---

## 4. Missing-Value, Substitution, and Synchronization Semantics

- **Never interpolate missing data:** Missing ball frames in Metrica (~32%–41% of match frames, dead-ball intervals) are emitted with `is_observed=false` and empty coordinates.
- **Substitutions vs. corruption:** Both DFL (separate `<FrameSet>` intervals) and Metrica (NaN outside active stint in CSV; `<DataFormatSpecification>` intervals in EPTS) cleanly represent substitutions; off-pitch bench players are not emitted as false missing observations.
- **DFL `<Delete>` records:** DFL event XMLs include 52–108 `<Delete/>` provider entries per match; these are excluded from `events.csv.gz` and counted in `integrity_report.json`.
- **Timezone alignment (DFL):** DFL tracking `T` uses UTC (`+00:00`) while DFL events `EventTime` use local European time (`+02:00`); `datetime.fromisoformat()` converts both to UTC epoch before computing period-relative `timestamp_s` and frame matching.
- **Dataset differences:**
  - DFL 1. Bundesliga (`J03WMX`, `J03WN1`) tracks 3 referees; DFL 2. Bundesliga (`J03WOH`–`J03WR9`) tracks 0 referees.
  - Metrica `Sample_Game_1` and `Sample_Game_2` declare no roles/goalkeepers (`entity_type=player`, `role=""`); Metrica `Sample_Game_3` (FIFA/EPTS) explicitly declares `Goalkeeper` and tactical `position_type`.
  - DFL normalized tracking is streamed in entity-major order (`FrameSet` order); Metrica normalized tracking is streamed in frame-major order. Both satisfy strict per-entity monotonic `(frame_id, timestamp_s)` within each period file.

---

## 5. Actual Examples from Downloaded & Normalized Data

### Tracking row — DFL (`DFL-MAT-J03WMX`, Period 1, Frame `10000`)

```json
{
  "dataset": "dfl_idsse",
  "match_id": "DFL-MAT-J03WMX",
  "period": "1",
  "frame_id": "10000",
  "timestamp_s": "0.0000",
  "fps": "25.00",
  "entity_id": "dfl_idsse:DFL-MAT-J03WMX:referee:DFL-OBJ-00011W",
  "entity_type": "referee",
  "team_id": "",
  "role": "firstAssistant",
  "jersey_number": "",
  "native_x": "19.9500",
  "native_y": "-34.4500",
  "native_unit": "m",
  "native_coordinate_system": "dfl_center_y_up_m",
  "x_m": "72.4500",
  "y_m": "68.4500",
  "pitch_length_m": "105.00",
  "pitch_width_m": "68.00",
  "speed_mps": "0.0000",
  "vx_mps": "",
  "vy_mps": "",
  "is_observed": "true",
  "source_record_id": "DFL-OBJ-00011W:10000",
  "coordinate_transform_id": "dfl_center_y_up_to_goalx_top_left_m"
}
```

### Tracking row — Metrica Standard CSV (`Sample_Game_1`, Period 1, Frame `1`)

```json
{
  "dataset": "metrica",
  "match_id": "Sample_Game_1",
  "period": "1",
  "frame_id": "1",
  "timestamp_s": "0.0000",
  "fps": "25.00",
  "entity_id": "metrica:Sample_Game_1:player:Player11",
  "entity_type": "player",
  "team_id": "metrica:Sample_Game_1:team:Home",
  "role": "",
  "jersey_number": "11",
  "native_x": "0.00082",
  "native_y": "0.48238",
  "native_unit": "normalized_pitch",
  "native_coordinate_system": "metrica_top_left_norm",
  "x_m": "0.0861",
  "y_m": "32.8018",
  "pitch_length_m": "105.00",
  "pitch_width_m": "68.00",
  "speed_mps": "",
  "vx_mps": "",
  "vy_mps": "",
  "is_observed": "true",
  "source_record_id": "Player11:1",
  "coordinate_transform_id": "metrica_top_left_norm_to_goalx_top_left_m"
}
```

### Tracking row — Metrica FIFA/EPTS (`Sample_Game_3`, Period 1, Frame `1`)

```json
{
  "dataset": "metrica",
  "match_id": "Sample_Game_3",
  "period": "1",
  "frame_id": "1",
  "timestamp_s": "0.0000",
  "fps": "25.00",
  "entity_id": "metrica:Sample_Game_3:goalkeeper:P3578",
  "entity_type": "goalkeeper",
  "team_id": "metrica:Sample_Game_3:team:FIFATMA",
  "role": "Goalkeeper",
  "jersey_number": "11",
  "native_x": "0.84722",
  "native_y": "0.52855",
  "native_unit": "normalized_pitch",
  "native_coordinate_system": "metrica_top_left_norm",
  "x_m": "88.9581",
  "y_m": "35.9414",
  "pitch_length_m": "105.00",
  "pitch_width_m": "68.00",
  "speed_mps": "",
  "vx_mps": "",
  "vy_mps": "",
  "is_observed": "true",
  "source_record_id": "P3578:1",
  "coordinate_transform_id": "metrica_top_left_norm_to_goalx_top_left_m"
}
```

### Verified Event-to-Tracking Synchronization Examples

- **DFL (`DFL-MAT-J03WMX`, Event `18226500000007`, `Play` at frame `10061`, `t=2.459 s`):** Event canonical `(38.27, 34.20) m` vs. acting player `DFL-OBJ-0027KL` tracking `(38.45, 34.51) m` — spatial distance **`0.358 m`**, `|Δt| = 0.019 s`.
- **Metrica `Sample_Game_1` (Event `2`, `PASS` at frame `1`, `t=0.0 s`):** Event canonical `(47.25, 26.52) m` vs. `Player19` & ball tracking `(47.75, 26.32) m` — spatial distance **`0.534 m`**, `|Δt| = 0.0 s`.
- **Metrica `Sample_Game_3` (Event `2`, `PASS` at frame `361`, `t=14.4 s`):** Event canonical `(52.63, 33.13) m` vs. `P3577` & ball tracking `(52.63, 33.13) m` — spatial distance **`0.000 m`**, `|Δt| = 0.0 s`.
