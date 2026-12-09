"""Streaming normalized data adapter for Metrica Sports Sample Data.

Supports BOTH native formats present in `https://github.com/metrica-sports/sample-data`:
1. `standard_csv` (`Sample_Game_1`, `Sample_Game_2`):
   - Paired Home/Away wide CSVs with 3 header rows + `RawEventsData.csv`.
   - Normalized [0, 1] x [0, 1] coordinates, top-left (0, 0), +x right, +y down.
   - Pitch dimensions 105 m x 68 m; 25.0 fps.
   - Does not declare explicit goalkeeper/tactical roles (preserved as `player`, `role=None`).
2. `fifa_epts` (`Sample_Game_3`):
   - `Sample_Game_3_metadata.xml` + `Sample_Game_3_tracking.txt` + `Sample_Game_3_events.json`.
   - Normalized [0, 1] x [0, 1] coordinates, top-left (0, 0), +x right, +y down.
   - Explicit `<FieldSize>` (105 x 68 m), `<FrameRate>` (25), `<DataFormatSpecifications>`
     per substitution interval, and player `position_type` (including `Goalkeeper`).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import zip_longest
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from .common_schema import (
    EVENT_FIELDS,
    StreamingCSVWriter,
    TRACKING_FIELDS,
    make_entity_id,
    make_event_id,
    make_team_id,
    write_json,
)
from .coordinates import (
    TRANSFORM_METRICA_TO_GOALX,
    TRANSFORM_SPECS,
    metrica_to_goalx,
)

DATASET_NAME = "metrica"
DEFAULT_PITCH_LENGTH_M = 105.0
DEFAULT_PITCH_WIDTH_M = 68.0
DEFAULT_FPS = 25.0


@dataclass(frozen=True)
class MetricaGameFiles:
    match_id: str
    format_kind: str  # "standard_csv" or "fifa_epts"
    game_dir: Path
    home_csv: Path | None = None
    away_csv: Path | None = None
    events_csv: Path | None = None
    metadata_xml: Path | None = None
    tracking_txt: Path | None = None
    events_json: Path | None = None


def coordinate_system_info() -> dict[str, object]:
    """Return explicit native-to-canonical coordinate metadata for Metrica Sports."""
    return {
        "dataset": DATASET_NAME,
        "tracking": TRANSFORM_SPECS[TRANSFORM_METRICA_TO_GOALX],
        "events": TRANSFORM_SPECS[TRANSFORM_METRICA_TO_GOALX],
        "canonical_target": {
            "unit": "m",
            "origin": "top_left",
            "x_direction": "right",
            "y_direction": "down_bottom_touchline",
            "attack_normalized": False,
        },
    }


def inventory_metrica(root_dir: str | Path) -> list[MetricaGameFiles]:
    """Discover all Metrica sample games and identify their native formats."""
    root = Path(root_dir)
    data_dir = root / "data" if (root / "data").is_dir() else root
    if not data_dir.exists():
        raise FileNotFoundError(f"Metrica data directory not found: {data_dir}")

    games: list[MetricaGameFiles] = []
    for sub in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        mid = sub.name
        home_csv = sub / f"{mid}_RawTrackingData_Home_Team.csv"
        away_csv = sub / f"{mid}_RawTrackingData_Away_Team.csv"
        events_csv = sub / f"{mid}_RawEventsData.csv"
        meta_xml = sub / f"{mid}_metadata.xml"
        track_txt = sub / f"{mid}_tracking.txt"
        ev_json = sub / f"{mid}_events.json"

        if home_csv.exists() and away_csv.exists():
            games.append(
                MetricaGameFiles(
                    match_id=mid,
                    format_kind="standard_csv",
                    game_dir=sub,
                    home_csv=home_csv,
                    away_csv=away_csv,
                    events_csv=events_csv if events_csv.exists() else None,
                )
            )
        elif meta_xml.exists() and track_txt.exists():
            games.append(
                MetricaGameFiles(
                    match_id=mid,
                    format_kind="fifa_epts",
                    game_dir=sub,
                    metadata_xml=meta_xml,
                    tracking_txt=track_txt,
                    events_json=ev_json if ev_json.exists() else None,
                )
            )
    return games


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    s = value.strip()
    if not s or s.lower() == "nan":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _fmt_float(value: float | None, decimals: int = 4) -> str:
    if value is None:
        return ""
    return f"{value:.{decimals}f}"


def _parse_standard_header(hdr_teams: list[str], hdr_jerseys: list[str], hdr_names: list[str]) -> tuple[list[dict[str, object]], int]:
    """Parse Metrica standard CSV 3-row header into player column specs and ball x-column index."""
    players: list[dict[str, object]] = []
    ball_col: int | None = None
    col = 3
    n_cols = len(hdr_names)
    while col + 1 < n_cols:
        name = hdr_names[col].strip()
        if not name:
            col += 1
            continue
        if name.lower() == "ball":
            ball_col = col
            col += 2
            continue
        team = hdr_teams[col].strip() if col < len(hdr_teams) else ""
        jersey = hdr_jerseys[col].strip() if col < len(hdr_jerseys) else ""
        players.append({"name": name, "team": team, "jersey": jersey, "x_col": col, "y_col": col + 1})
        col += 2
    if ball_col is None:
        raise ValueError("Ball column pair not found in Metrica standard CSV header")
    return players, ball_col


def inspect_game_metadata(game: MetricaGameFiles) -> dict[str, object]:
    """Inspect metadata without loading full tracking arrays into memory."""
    if game.format_kind == "standard_csv":
        assert game.home_csv is not None and game.away_csv is not None
        with game.home_csv.open("r", encoding="utf-8", newline="") as fh, game.away_csv.open("r", encoding="utf-8", newline="") as fa:
            rh, ra = csv.reader(fh), csv.reader(fa)
            h_players, _ = _parse_standard_header(next(rh), next(rh), next(rh))
            a_players, _ = _parse_standard_header(next(ra), next(ra), next(ra))
        return {
            "match_id": game.match_id,
            "format_kind": game.format_kind,
            "pitch_length_m": DEFAULT_PITCH_LENGTH_M,
            "pitch_width_m": DEFAULT_PITCH_WIDTH_M,
            "fps": DEFAULT_FPS,
            "home_players": [p["name"] for p in h_players],
            "away_players": [p["name"] for p in a_players],
            "roles_declared": False,
        }
    if game.format_kind == "fifa_epts":
        assert game.metadata_xml is not None
        meta = _parse_epts_metadata(game.metadata_xml)
        return {
            "match_id": game.match_id,
            "format_kind": game.format_kind,
            "pitch_length_m": meta["pitch_length_m"],
            "pitch_width_m": meta["pitch_width_m"],
            "fps": meta["fps"],
            "teams": meta["teams"],
            "player_count": len(meta["players"]),
            "period_ranges": meta["period_ranges"],
            "data_format_spec_count": len(meta["specs"]),
            "roles_declared": True,
        }
    raise ValueError(f"Unsupported Metrica format_kind: {game.format_kind}")


def _normalize_standard_csv(
    game: MetricaGameFiles,
    out_dir: Path,
    *,
    compress: bool,
    clock_tolerance_s: float = 1e-3,
) -> dict[str, object]:
    assert game.home_csv is not None and game.away_csv is not None
    match_id = game.match_id
    pitch_l = DEFAULT_PITCH_LENGTH_M
    pitch_w = DEFAULT_PITCH_WIDTH_M
    fps = DEFAULT_FPS
    match_out = out_dir / DATASET_NAME / match_id
    match_out.mkdir(parents=True, exist_ok=True)
    ext = ".csv.gz" if compress else ".csv"

    writers: dict[int, StreamingCSVWriter] = {}
    tracking_paths: dict[int, str] = {}
    period_start_frame: dict[int, int] = {}
    period_start_native_time: dict[int, float] = {}
    period_end_frame: dict[int, int] = {}
    period_frame_count: dict[int, int] = {}
    period_frame_set: dict[int, set[int]] = {}
    max_clock_residual_s = 0.0
    distinct_entities_by_type: dict[str, set[str]] = {}
    distinct_teams: set[str] = set()
    ball_missing_frames = 0
    ball_observed_frames = 0
    total_rows = 0
    out_of_bounds_rows = 0

    pitch_l_str = f"{pitch_l:.2f}"
    pitch_w_str = f"{pitch_w:.2f}"
    fps_str = f"{fps:.2f}"
    ball_eid = make_entity_id(DATASET_NAME, match_id, "ball", "ball")
    distinct_entities_by_type.setdefault("ball", set()).add(ball_eid)

    # Track previous observed (frame_id, x_m, y_m) per entity for causal velocity
    prev_state: dict[str, tuple[int, float, float]] = {}

    try:
        with game.home_csv.open("r", encoding="utf-8", newline="") as fh, game.away_csv.open("r", encoding="utf-8", newline="") as fa:
            rh, ra = csv.reader(fh), csv.reader(fa)
            h_players, h_ball_col = _parse_standard_header(next(rh), next(rh), next(rh))
            a_players, a_ball_col = _parse_standard_header(next(ra), next(ra), next(ra))

            home_team_ns = make_team_id(DATASET_NAME, match_id, "Home") or ""
            away_team_ns = make_team_id(DATASET_NAME, match_id, "Away") or ""
            distinct_teams.update([home_team_ns, away_team_ns])

            for p in h_players:
                p["entity_id"] = make_entity_id(DATASET_NAME, match_id, str(p["name"]), "player")
                p["team_id"] = home_team_ns
            for p in a_players:
                p["entity_id"] = make_entity_id(DATASET_NAME, match_id, str(p["name"]), "player")
                p["team_id"] = away_team_ns

            for row_idx, (row_h, row_a) in enumerate(zip_longest(rh, ra), start=1):
                if row_h is None or row_a is None:
                    raise ValueError(
                        f"Home/Away CSV row count mismatch in {match_id} at data row {row_idx}: "
                        f"home_missing={row_h is None}, away_missing={row_a is None}"
                    )
                period = int(row_h[0])
                frame_id = int(row_h[1])
                native_time_h = _parse_float(row_h[2])
                native_time_a = _parse_float(row_a[2])
                if int(row_a[0]) != period or int(row_a[1]) != frame_id:
                    raise ValueError(
                        f"Home/Away alignment mismatch in {match_id}: "
                        f"home=({row_h[0]},{row_h[1]}) vs away=({row_a[0]},{row_a[1]})"
                    )
                if native_time_h is None or native_time_a is None or abs(native_time_h - native_time_a) > clock_tolerance_s:
                    raise ValueError(
                        f"Home/Away native Time [s] mismatch in {match_id} at period={period}, frame={frame_id}: "
                        f"home={row_h[2]!r} vs away={row_a[2]!r}"
                    )
                if period not in writers:
                    p_path = match_out / f"tracking_p{period}{ext}"
                    tracking_paths[period] = str(p_path)
                    w = StreamingCSVWriter(p_path, TRACKING_FIELDS)
                    w.__enter__()
                    writers[period] = w
                    period_start_frame[period] = frame_id
                    period_start_native_time[period] = native_time_h
                    period_frame_count[period] = 0
                    period_frame_set[period] = set()
                    prev_state.clear()

                w = writers[period]
                period_end_frame[period] = frame_id
                period_frame_count[period] += 1
                period_frame_set[period].add(frame_id)
                ts_s = (frame_id - period_start_frame[period]) / fps
                native_elapsed = native_time_h - period_start_native_time[period]
                clock_res = abs(native_elapsed - ts_s)
                if clock_res > max_clock_residual_s:
                    max_clock_residual_s = clock_res
                if clock_res > clock_tolerance_s:
                    raise ValueError(
                        f"Inconsistent Metrica Time [s] clock in {match_id} at period={period}, frame={frame_id}: "
                        f"native_elapsed={native_elapsed:.6f}s vs frame_derived={ts_s:.6f}s (residual={clock_res:.6f}s)"
                    )
                ts_str = f"{ts_s:.4f}"

                # Emit observed players (home + away); NaN indicates bench/off-pitch substitution state
                for source_row, plist in ((row_h, h_players), (row_a, a_players)):
                    for p in plist:
                        nx = _parse_float(source_row[int(p["x_col"])])
                        ny = _parse_float(source_row[int(p["y_col"])])
                        if nx is None or ny is None:
                            continue
                        eid = str(p["entity_id"])
                        distinct_entities_by_type.setdefault("player", set()).add(eid)
                        x_m = nx * pitch_l
                        y_m = ny * pitch_w
                        if not (-5.0 <= x_m <= pitch_l + 5.0 and -5.0 <= y_m <= pitch_w + 5.0):
                            out_of_bounds_rows += 1
                        vx = vy = spd = None
                        prev = prev_state.get(eid)
                        if prev is not None and frame_id == prev[0] + 1:
                            vx = (x_m - prev[1]) * fps
                            vy = (y_m - prev[2]) * fps
                            spd = math.hypot(vx, vy)
                        prev_state[eid] = (frame_id, x_m, y_m)

                        w.writerow_tuple(
                            (
                                DATASET_NAME,
                                match_id,
                                period,
                                frame_id,
                                ts_str,
                                fps_str,
                                eid,
                                "player",
                                p["team_id"],
                                "",
                                p["jersey"],
                                f"{nx:.5f}",
                                f"{ny:.5f}",
                                "normalized_pitch",
                                "metrica_top_left_norm",
                                f"{x_m:.4f}",
                                f"{y_m:.4f}",
                                pitch_l_str,
                                pitch_w_str,
                                _fmt_float(spd, 4),
                                _fmt_float(vx, 4),
                                _fmt_float(vy, 4),
                                "true",
                                f"{p['name']}:{frame_id}",
                                TRANSFORM_METRICA_TO_GOALX,
                                "",
                                "",
                                "",
                            )
                        )
                        total_rows += 1

                # Always emit ball row so missing/dead-ball frames remain explicitly unobserved
                bx_n = _parse_float(row_h[h_ball_col])
                by_n = _parse_float(row_h[h_ball_col + 1])
                if bx_n is None or by_n is None:
                    bx_n = _parse_float(row_a[a_ball_col])
                    by_n = _parse_float(row_a[a_ball_col + 1])
                if bx_n is None or by_n is None:
                    ball_missing_frames += 1
                    w.writerow_tuple(
                        (
                            DATASET_NAME,
                            match_id,
                            period,
                            frame_id,
                            ts_str,
                            fps_str,
                            ball_eid,
                            "ball",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "normalized_pitch",
                            "metrica_top_left_norm",
                            "",
                            "",
                            pitch_l_str,
                            pitch_w_str,
                            "",
                            "",
                            "",
                            "false",
                            f"Ball:{frame_id}",
                            TRANSFORM_METRICA_TO_GOALX,
                            "",
                            "",
                            "",
                        )
                    )
                    total_rows += 1
                else:
                    ball_observed_frames += 1
                    bx_m = bx_n * pitch_l
                    by_m = by_n * pitch_w
                    if not (-5.0 <= bx_m <= pitch_l + 5.0 and -5.0 <= by_m <= pitch_w + 5.0):
                        out_of_bounds_rows += 1
                    vx = vy = spd = None
                    prev = prev_state.get(ball_eid)
                    if prev is not None and frame_id == prev[0] + 1:
                        vx = (bx_m - prev[1]) * fps
                        vy = (by_m - prev[2]) * fps
                        spd = math.hypot(vx, vy)
                    prev_state[ball_eid] = (frame_id, bx_m, by_m)
                    w.writerow_tuple(
                        (
                            DATASET_NAME,
                            match_id,
                            period,
                            frame_id,
                            ts_str,
                            fps_str,
                            ball_eid,
                            "ball",
                            "",
                            "",
                            "",
                            f"{bx_n:.5f}",
                            f"{by_n:.5f}",
                            "normalized_pitch",
                            "metrica_top_left_norm",
                            f"{bx_m:.4f}",
                            f"{by_m:.4f}",
                            pitch_l_str,
                            pitch_w_str,
                            _fmt_float(spd, 4),
                            _fmt_float(vx, 4),
                            _fmt_float(vy, 4),
                            "true",
                            f"Ball:{frame_id}",
                            TRANSFORM_METRICA_TO_GOALX,
                            "",
                            "",
                            "",
                        )
                    )
                    total_rows += 1
    finally:
        for w in writers.values():
            w.__exit__(None, None, None)

    # Events CSV
    events_out_path: str | None = None
    events_written = 0
    events_synced = 0
    if game.events_csv is not None and game.events_csv.exists():
        ev_out = match_out / f"events{ext}"
        events_out_path = str(ev_out)
        with game.events_csv.open("r", encoding="utf-8", newline="") as f_ev, StreamingCSVWriter(ev_out, EVENT_FIELDS) as ev_w:
            reader = csv.DictReader(f_ev)
            for idx, er in enumerate(reader, start=1):
                period = int(er["Period"])
                start_frame = int(er["Start Frame"])
                in_tracking = start_frame in period_frame_set.get(period, set())
                if in_tracking:
                    events_synced += 1
                ts_s = (start_frame - period_start_frame[period]) / fps if period in period_start_frame else _parse_float(er.get("Start Time [s]"))
                sx_n = _parse_float(er.get("Start X"))
                sy_n = _parse_float(er.get("Start Y"))
                ex_n = _parse_float(er.get("End X"))
                ey_n = _parse_float(er.get("End Y"))
                sx_m = float(metrica_to_goalx(sx_n, sy_n, pitch_length_m=pitch_l, pitch_width_m=pitch_w)[0]) if sx_n is not None and sy_n is not None else None
                sy_m = float(metrica_to_goalx(sx_n, sy_n, pitch_length_m=pitch_l, pitch_width_m=pitch_w)[1]) if sx_n is not None and sy_n is not None else None
                ex_m = float(metrica_to_goalx(ex_n, ey_n, pitch_length_m=pitch_l, pitch_width_m=pitch_w)[0]) if ex_n is not None and ey_n is not None else None
                ey_m = float(metrica_to_goalx(ex_n, ey_n, pitch_length_m=pitch_l, pitch_width_m=pitch_w)[1]) if ex_n is not None and ey_n is not None else None
                raw_from = (er.get("From") or "").strip()
                raw_team = (er.get("Team") or "").strip()
                ev_w.writerow(
                    {
                        "dataset": DATASET_NAME,
                        "match_id": match_id,
                        "event_id": make_event_id(DATASET_NAME, match_id, str(idx)),
                        "period": period,
                        "timestamp_s": round(ts_s, 4) if ts_s is not None else None,
                        "frame_id": start_frame if in_tracking else None,
                        "event_type": (er.get("Type") or "").strip() or None,
                        "event_subtype": (er.get("Subtype") or "").strip() or None,
                        "team_id": make_team_id(DATASET_NAME, match_id, raw_team) if raw_team else None,
                        "player_id": make_entity_id(DATASET_NAME, match_id, raw_from, "player") if raw_from else None,
                        "start_x_m": round(sx_m, 4) if sx_m is not None else None,
                        "start_y_m": round(sy_m, 4) if sy_m is not None else None,
                        "end_x_m": round(ex_m, 4) if ex_m is not None else None,
                        "end_y_m": round(ey_m, 4) if ey_m is not None else None,
                        "source_event_id": str(idx),
                        "source_record_id": f"{game.events_csv.name}:{idx}",
                    }
                )
                events_written += 1

    periods_summary = [
        {
            "period": p,
            "fps": fps,
            "frame_count": period_frame_count[p],
            "frame_min": period_start_frame[p],
            "frame_max": period_end_frame[p],
            "duration_s": round((period_end_frame[p] - period_start_frame[p]) / fps, 3),
            "rows_written": writers[p].rows_written,
        }
        for p in sorted(writers)
    ]

    report = {
        "dataset": DATASET_NAME,
        "match_id": match_id,
        "format_kind": game.format_kind,
        "pitch_length_m": pitch_l,
        "pitch_width_m": pitch_w,
        "max_native_clock_residual_s": round(max_clock_residual_s, 9),
        "coordinate_system": coordinate_system_info(),
        "total_tracking_rows": total_rows,
        "ball_observed_frames": ball_observed_frames,
        "ball_missing_frames": ball_missing_frames,
        "out_of_bounds_rows_beyond_5m_margin": out_of_bounds_rows,
        "distinct_teams_in_tracking": sorted(distinct_teams),
        "distinct_entity_counts": {k: len(v) for k, v in sorted(distinct_entities_by_type.items())},
        "periods": periods_summary,
        "events": {
            "events_written": events_written,
            "events_synced_to_frame": events_synced,
            "events_without_frame_match": events_written - events_synced,
        },
        "outputs": {
            "tracking_by_period": {str(k): v for k, v in tracking_paths.items()},
            "events": events_out_path,
        },
    }
    write_json(match_out / "integrity_report.json", report)
    return report


def _parse_epts_metadata(meta_xml: Path) -> dict[str, object]:
    root = ET.parse(meta_xml).getroot()
    fps_text = root.findtext(".//GlobalConfig/FrameRate")
    fps = float(fps_text) if fps_text else DEFAULT_FPS

    params: dict[str, str] = {}
    for pp in root.findall(".//GlobalConfig/ProviderGlobalParameters/ProviderParameter"):
        name = pp.findtext("Name")
        val = pp.findtext("Value")
        if name and val:
            params[name.strip()] = val.strip()

    period_ranges: list[tuple[int, int, int]] = []
    for p_num, key in ((1, "first_half"), (2, "second_half"), (3, "first_extra_half"), (4, "second_extra_half")):
        s_val = params.get(f"{key}_start")
        e_val = params.get(f"{key}_end")
        if s_val and e_val:
            period_ranges.append((p_num, int(s_val), int(e_val)))

    field_w = root.findtext(".//FieldSize/Width")
    field_h = root.findtext(".//FieldSize/Height")
    pitch_l = float(field_w) if field_w else DEFAULT_PITCH_LENGTH_M
    pitch_w = float(field_h) if field_h else DEFAULT_PITCH_WIDTH_M

    teams = {}
    for t in root.findall(".//Teams/Team"):
        teams[t.attrib["id"]] = t.findtext("Name")

    players: dict[str, dict[str, object]] = {}
    for p in root.findall(".//Players/Player"):
        pid = p.attrib["id"]
        tid = p.attrib["teamId"]
        shirt = p.findtext("ShirtNumber") or ""
        pos_type = None
        for pp in p.findall(".//ProviderPlayerParameters/ProviderParameter"):
            if pp.findtext("Name") == "position_type":
                pos_type = pp.findtext("Value")
        etype = "goalkeeper" if pos_type and pos_type.lower() == "goalkeeper" else "player"
        players[pid] = {
            "player_id": pid,
            "team_id": tid,
            "name": p.findtext("Name"),
            "shirt_number": shirt,
            "role": pos_type or "",
            "entity_type": etype,
        }

    ch_to_pid: dict[str, str] = {}
    for ch in root.findall(".//PlayerChannels/PlayerChannel"):
        ch_to_pid[ch.attrib["id"]] = ch.attrib["playerId"]

    specs: list[tuple[int, int, list[str]]] = []
    for spec in root.findall(".//DataFormatSpecifications/DataFormatSpecification"):
        start_f = int(spec.attrib["startFrame"])
        end_f = int(spec.attrib["endFrame"])
        slot_pids: list[str] = []
        player_split = spec.find("./SplitRegister[@separator=';']")
        if player_split is not None:
            for sr in player_split.findall("SplitRegister"):
                refs = sr.findall("PlayerChannelRef")
                if refs:
                    slot_pids.append(ch_to_pid[refs[0].attrib["playerChannelId"]])
        specs.append((start_f, end_f, slot_pids))
    specs.sort(key=lambda x: x[0])

    return {
        "fps": fps,
        "pitch_length_m": pitch_l,
        "pitch_width_m": pitch_w,
        "period_ranges": period_ranges,
        "teams": teams,
        "players": players,
        "specs": specs,
    }


def _normalize_fifa_epts(game: MetricaGameFiles, out_dir: Path, *, compress: bool) -> dict[str, object]:
    assert game.metadata_xml is not None and game.tracking_txt is not None
    meta = _parse_epts_metadata(game.metadata_xml)
    match_id = game.match_id
    fps = float(meta["fps"])
    pitch_l = float(meta["pitch_length_m"])
    pitch_w = float(meta["pitch_width_m"])
    period_ranges: list[tuple[int, int, int]] = meta["period_ranges"]  # type: ignore[assignment]
    players_meta: dict[str, dict[str, object]] = meta["players"]  # type: ignore[assignment]
    specs: list[tuple[int, int, list[str]]] = meta["specs"]  # type: ignore[assignment]

    match_out = out_dir / DATASET_NAME / match_id
    match_out.mkdir(parents=True, exist_ok=True)
    ext = ".csv.gz" if compress else ".csv"

    # Pre-namespace player metadata
    p_lookup: dict[str, tuple[str, str, str, str, str]] = {}
    for pid, pinfo in players_meta.items():
        etype = str(pinfo["entity_type"])
        eid_ns = make_entity_id(DATASET_NAME, match_id, pid, etype)
        tid_ns = make_team_id(DATASET_NAME, match_id, str(pinfo["team_id"])) or ""
        p_lookup[pid] = (eid_ns, etype, tid_ns, str(pinfo["role"]), str(pinfo["shirt_number"]))

    ball_eid = make_entity_id(DATASET_NAME, match_id, "ball", "ball")
    pitch_l_str = f"{pitch_l:.2f}"
    pitch_w_str = f"{pitch_w:.2f}"
    fps_str = f"{fps:.2f}"

    writers: dict[int, StreamingCSVWriter] = {}
    tracking_paths: dict[int, str] = {}
    period_start_frame: dict[int, int] = {}
    period_end_frame: dict[int, int] = {}
    period_frame_count: dict[int, int] = {}
    period_frame_set: dict[int, set[int]] = {}
    distinct_entities_by_type: dict[str, set[str]] = {"ball": {ball_eid}}
    distinct_teams: set[str] = set()
    ball_observed_frames = 0
    ball_missing_frames = 0
    player_nan_slots = 0
    out_of_bounds_rows = 0
    total_rows = 0
    prev_state: dict[str, tuple[int, float, float]] = {}

    def _period_for_frame(fid: int) -> int | None:
        for p_num, p_start, p_end in period_ranges:
            if p_start <= fid <= p_end:
                return p_num
        return None

    spec_idx = 0
    try:
        with game.tracking_txt.open("r", encoding="utf-8") as f_trk:
            for line in f_trk:
                raw = line.strip()
                if not raw:
                    continue
                parts = raw.split(":")
                if len(parts) < 3:
                    continue
                frame_id = int(parts[0])
                period = _period_for_frame(frame_id)
                if period is None:
                    continue

                while spec_idx + 1 < len(specs) and frame_id > specs[spec_idx][1]:
                    spec_idx += 1
                s_start, s_end, slot_pids = specs[spec_idx]
                if not (s_start <= frame_id <= s_end):
                    # Fallback linear scan if frames are non-contiguous
                    matched = None
                    for sp in specs:
                        if sp[0] <= frame_id <= sp[1]:
                            matched = sp[2]
                            break
                    if matched is None:
                        raise ValueError(f"No EPTS DataFormatSpecification covers frame {frame_id} in {match_id}")
                    slot_pids = matched

                if period not in writers:
                    p_path = match_out / f"tracking_p{period}{ext}"
                    tracking_paths[period] = str(p_path)
                    w = StreamingCSVWriter(p_path, TRACKING_FIELDS)
                    w.__enter__()
                    writers[period] = w
                    period_start_frame[period] = frame_id
                    period_frame_count[period] = 0
                    period_frame_set[period] = set()
                    prev_state.clear()

                w = writers[period]
                period_end_frame[period] = frame_id
                period_frame_count[period] += 1
                period_frame_set[period].add(frame_id)
                ts_s = (frame_id - period_start_frame[period]) / fps
                ts_str = f"{ts_s:.4f}"

                player_tokens = parts[1].split(";")
                if len(player_tokens) != len(slot_pids):
                    raise ValueError(
                        f"EPTS player slot/token length mismatch in {match_id} at frame {frame_id}: "
                        f"expected {len(slot_pids)} slots from metadata, got {len(player_tokens)} tokens"
                    )
                for pid, xy_tok in zip(slot_pids, player_tokens):
                    xy_parts = xy_tok.split(",")
                    nx = _parse_float(xy_parts[0]) if len(xy_parts) >= 2 else None
                    ny = _parse_float(xy_parts[1]) if len(xy_parts) >= 2 else None
                    eid_ns, etype, tid_ns, role, jersey = p_lookup[pid]
                    distinct_entities_by_type.setdefault(etype, set()).add(eid_ns)
                    if tid_ns:
                        distinct_teams.add(tid_ns)
                    if nx is None or ny is None:
                        player_nan_slots += 1
                        w.writerow_tuple(
                            (
                                DATASET_NAME,
                                match_id,
                                period,
                                frame_id,
                                ts_str,
                                fps_str,
                                eid_ns,
                                etype,
                                tid_ns,
                                role,
                                jersey,
                                "",
                                "",
                                "normalized_pitch",
                                "metrica_top_left_norm",
                                "",
                                "",
                                pitch_l_str,
                                pitch_w_str,
                                "",
                                "",
                                "",
                                "false",
                                f"{pid}:{frame_id}",
                                TRANSFORM_METRICA_TO_GOALX,
                                "",
                                "",
                                "",
                            )
                        )
                        total_rows += 1
                        continue
                    x_m = nx * pitch_l
                    y_m = ny * pitch_w
                    if not (-5.0 <= x_m <= pitch_l + 5.0 and -5.0 <= y_m <= pitch_w + 5.0):
                        out_of_bounds_rows += 1
                    vx = vy = spd = None
                    prev = prev_state.get(eid_ns)
                    if prev is not None and frame_id == prev[0] + 1:
                        vx = (x_m - prev[1]) * fps
                        vy = (y_m - prev[2]) * fps
                        spd = math.hypot(vx, vy)
                    prev_state[eid_ns] = (frame_id, x_m, y_m)
                    w.writerow_tuple(
                        (
                            DATASET_NAME,
                            match_id,
                            period,
                            frame_id,
                            ts_str,
                            fps_str,
                            eid_ns,
                            etype,
                            tid_ns,
                            role,
                            jersey,
                            f"{nx:.5f}",
                            f"{ny:.5f}",
                            "normalized_pitch",
                            "metrica_top_left_norm",
                            f"{x_m:.4f}",
                            f"{y_m:.4f}",
                            pitch_l_str,
                            pitch_w_str,
                            _fmt_float(spd, 4),
                            _fmt_float(vx, 4),
                            _fmt_float(vy, 4),
                            "true",
                            f"{pid}:{frame_id}",
                            TRANSFORM_METRICA_TO_GOALX,
                            "",
                            "",
                            "",
                        )
                    )
                    total_rows += 1

                # Ball token
                b_parts = parts[2].split(",")
                bx_n = _parse_float(b_parts[0]) if len(b_parts) >= 2 else None
                by_n = _parse_float(b_parts[1]) if len(b_parts) >= 2 else None
                if bx_n is None or by_n is None:
                    ball_missing_frames += 1
                    w.writerow_tuple(
                        (
                            DATASET_NAME,
                            match_id,
                            period,
                            frame_id,
                            ts_str,
                            fps_str,
                            ball_eid,
                            "ball",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "normalized_pitch",
                            "metrica_top_left_norm",
                            "",
                            "",
                            pitch_l_str,
                            pitch_w_str,
                            "",
                            "",
                            "",
                            "false",
                            f"Ball:{frame_id}",
                            TRANSFORM_METRICA_TO_GOALX,
                            "",
                            "",
                            "",
                        )
                    )
                    total_rows += 1
                else:
                    ball_observed_frames += 1
                    bx_m = bx_n * pitch_l
                    by_m = by_n * pitch_w
                    if not (-5.0 <= bx_m <= pitch_l + 5.0 and -5.0 <= by_m <= pitch_w + 5.0):
                        out_of_bounds_rows += 1
                    vx = vy = spd = None
                    prev = prev_state.get(ball_eid)
                    if prev is not None and frame_id == prev[0] + 1:
                        vx = (bx_m - prev[1]) * fps
                        vy = (by_m - prev[2]) * fps
                        spd = math.hypot(vx, vy)
                    prev_state[ball_eid] = (frame_id, bx_m, by_m)
                    w.writerow_tuple(
                        (
                            DATASET_NAME,
                            match_id,
                            period,
                            frame_id,
                            ts_str,
                            fps_str,
                            ball_eid,
                            "ball",
                            "",
                            "",
                            "",
                            f"{bx_n:.5f}",
                            f"{by_n:.5f}",
                            "normalized_pitch",
                            "metrica_top_left_norm",
                            f"{bx_m:.4f}",
                            f"{by_m:.4f}",
                            pitch_l_str,
                            pitch_w_str,
                            _fmt_float(spd, 4),
                            _fmt_float(vx, 4),
                            _fmt_float(vy, 4),
                            "true",
                            f"Ball:{frame_id}",
                            TRANSFORM_METRICA_TO_GOALX,
                            "",
                            "",
                            "",
                        )
                    )
                    total_rows += 1
    finally:
        for w in writers.values():
            w.__exit__(None, None, None)

    # Events JSON
    events_out_path: str | None = None
    events_written = 0
    events_synced = 0
    if game.events_json is not None and game.events_json.exists():
        payload = json.loads(game.events_json.read_text(encoding="utf-8"))
        ev_list = payload.get("data", []) if isinstance(payload, dict) else payload
        ev_out = match_out / f"events{ext}"
        events_out_path = str(ev_out)
        with StreamingCSVWriter(ev_out, EVENT_FIELDS) as ev_w:
            for idx, ev in enumerate(ev_list, start=1):
                period = int(ev["period"])
                start = ev.get("start") or {}
                end = ev.get("end") or {}
                start_frame = int(start["frame"]) if start.get("frame") is not None else None
                in_tracking = start_frame is not None and start_frame in period_frame_set.get(period, set())
                if in_tracking:
                    events_synced += 1
                ts_s = (
                    (start_frame - period_start_frame[period]) / fps
                    if start_frame is not None and period in period_start_frame
                    else (_parse_float(str(start.get("time"))) if start.get("time") is not None else None)
                )
                sx_n = start.get("x")
                sy_n = start.get("y")
                ex_n = end.get("x")
                ey_n = end.get("y")
                sx_m = float(sx_n) * pitch_l if sx_n is not None and math.isfinite(float(sx_n)) else None
                sy_m = float(sy_n) * pitch_w if sy_n is not None and math.isfinite(float(sy_n)) else None
                ex_m = float(ex_n) * pitch_l if ex_n is not None and math.isfinite(float(ex_n)) else None
                ey_m = float(ey_n) * pitch_w if ey_n is not None and math.isfinite(float(ey_n)) else None

                sub = ev.get("subtypes")
                if isinstance(sub, dict):
                    subtype = sub.get("name")
                elif isinstance(sub, list):
                    subtype = ":".join(str(s.get("name")) for s in sub if isinstance(s, dict) and s.get("name")) or None
                else:
                    subtype = None

                team_obj = ev.get("team") or {}
                from_obj = ev.get("from") or {}
                raw_tid = team_obj.get("id")
                raw_pid = from_obj.get("id")
                if raw_pid and raw_pid in p_lookup:
                    player_ns = p_lookup[raw_pid][0]
                elif raw_pid:
                    player_ns = make_entity_id(DATASET_NAME, match_id, str(raw_pid), "player")
                else:
                    player_ns = None

                src_id = str(ev.get("index", idx))
                ev_w.writerow(
                    {
                        "dataset": DATASET_NAME,
                        "match_id": match_id,
                        "event_id": make_event_id(DATASET_NAME, match_id, src_id),
                        "period": period,
                        "timestamp_s": round(ts_s, 4) if ts_s is not None else None,
                        "frame_id": start_frame if in_tracking else None,
                        "event_type": (ev.get("type") or {}).get("name"),
                        "event_subtype": subtype,
                        "team_id": make_team_id(DATASET_NAME, match_id, str(raw_tid)) if raw_tid else None,
                        "player_id": player_ns,
                        "start_x_m": round(sx_m, 4) if sx_m is not None else None,
                        "start_y_m": round(sy_m, 4) if sy_m is not None else None,
                        "end_x_m": round(ex_m, 4) if ex_m is not None else None,
                        "end_y_m": round(ey_m, 4) if ey_m is not None else None,
                        "source_event_id": src_id,
                        "source_record_id": f"{game.events_json.name}:{src_id}",
                    }
                )
                events_written += 1

    periods_summary = [
        {
            "period": p,
            "fps": fps,
            "frame_count": period_frame_count[p],
            "frame_min": period_start_frame[p],
            "frame_max": period_end_frame[p],
            "duration_s": round((period_end_frame[p] - period_start_frame[p]) / fps, 3),
            "rows_written": writers[p].rows_written,
        }
        for p in sorted(writers)
    ]

    report = {
        "dataset": DATASET_NAME,
        "match_id": match_id,
        "format_kind": game.format_kind,
        "pitch_length_m": pitch_l,
        "pitch_width_m": pitch_w,
        "clock_source": "frame_count_and_metadata_fps",
        "coordinate_system": coordinate_system_info(),
        "total_tracking_rows": total_rows,
        "ball_observed_frames": ball_observed_frames,
        "ball_missing_frames": ball_missing_frames,
        "player_unobserved_slot_rows": player_nan_slots,
        "out_of_bounds_rows_beyond_5m_margin": out_of_bounds_rows,
        "distinct_teams_in_tracking": sorted(distinct_teams),
        "distinct_entity_counts": {k: len(v) for k, v in sorted(distinct_entities_by_type.items())},
        "periods": periods_summary,
        "events": {
            "events_written": events_written,
            "events_synced_to_frame": events_synced,
            "events_without_frame_match": events_written - events_synced,
        },
        "outputs": {
            "tracking_by_period": {str(k): v for k, v in tracking_paths.items()},
            "events": events_out_path,
        },
    }
    write_json(match_out / "integrity_report.json", report)
    return report


def normalize_game(
    game: MetricaGameFiles,
    out_dir: str | Path,
    *,
    compress: bool = True,
) -> dict[str, object]:
    """Stream-normalize one Metrica sample game (standard CSV or FIFA/EPTS)."""
    out_path = Path(out_dir)
    if game.format_kind == "standard_csv":
        return _normalize_standard_csv(game, out_path, compress=compress)
    if game.format_kind == "fifa_epts":
        return _normalize_fifa_epts(game, out_path, compress=compress)
    raise ValueError(f"Unsupported Metrica format_kind: {game.format_kind}")
