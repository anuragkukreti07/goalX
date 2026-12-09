"""Streaming normalized data adapter for DFL / IDSSE Sportec XML tracking and event data.

Data source:
- Primary mirror: https://huggingface.co/datasets/pysport/idsse-data
- Original dataset: https://doi.org/10.6084/m9.figshare.28196177
- Paper: Bassek et al., Scientific Data (2025), https://doi.org/10.1038/s41597-025-04505-y

Verified native conventions (from actual files in `pysport/idsse-data`):
- Tracking (`DFL_04_03_positions_raw_observed_*.xml`):
  * Entity-major `<FrameSet>` per period (`firstHalf`, `secondHalf`) and entity.
  * Pitch centre origin (0, 0) in metres; +X right, +Y up (toward top touchline).
  * Speed attribute `S` is in km/h (converted to m/s via `S / 3.6`).
  * Timestamps `T` are ISO-8601 UTC (`+00:00`) at 25.0 fps (0.04 s step).
- Events (`DFL_03_02_events_raw_*.xml`):
  * Pitch bottom-left origin (0, 0) in metres; +X right, +Y up (toward top touchline).
  * `EventTime` is ISO-8601 with local timezone offset (e.g., `+02:00`); aligned via UTC epoch.
  * `<Delete/>` records are provider deletions and are excluded from normalized events.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import re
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
    TRANSFORM_DFL_EVENT_TO_GOALX,
    TRANSFORM_DFL_TRACKING_TO_GOALX,
    TRANSFORM_SPECS,
    dfl_event_to_goalx,
    dfl_tracking_to_goalx,
)

DATASET_NAME = "dfl_idsse"
GAME_SECTION_TO_PERIOD: dict[str, int] = {
    "firstHalf": 1,
    "secondHalf": 2,
    "firstHalfExtra": 3,
    "secondHalfExtra": 4,
}
_MATCH_ID_RE = re.compile(r"(DFL-MAT-[A-Z0-9]+)\.xml$")


@dataclass(frozen=True)
class DFLMatchFiles:
    match_id: str
    competition_id: str
    matchinfo_path: Path
    events_path: Path | None
    positions_path: Path | None


def coordinate_system_info() -> dict[str, object]:
    """Return explicit native-to-canonical coordinate metadata for DFL/IDSSE."""
    return {
        "dataset": DATASET_NAME,
        "tracking": TRANSFORM_SPECS[TRANSFORM_DFL_TRACKING_TO_GOALX],
        "events": TRANSFORM_SPECS[TRANSFORM_DFL_EVENT_TO_GOALX],
        "canonical_target": {
            "unit": "m",
            "origin": "top_left",
            "x_direction": "right",
            "y_direction": "down_bottom_touchline",
            "attack_normalized": False,
        },
    }


def inventory_dfl(root_dir: str | Path) -> list[DFLMatchFiles]:
    """Discover all DFL/IDSSE matches and pair metadata, events, and tracking XML files."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"DFL directory does not exist: {root}")

    matches: dict[str, dict[str, Path | str]] = {}
    for xml_path in sorted(root.glob("DFL_*.xml")):
        m = _MATCH_ID_RE.search(xml_path.name)
        if not m:
            continue
        match_id = m.group(1)
        comp_m = re.search(r"(DFL-COM-[A-Z0-9]+)", xml_path.name)
        comp_id = comp_m.group(1) if comp_m else "unknown"
        entry = matches.setdefault(match_id, {"competition_id": comp_id})
        if xml_path.name.startswith("DFL_02_01_matchinformation_"):
            entry["matchinfo"] = xml_path
        elif xml_path.name.startswith("DFL_03_02_events_raw_"):
            entry["events"] = xml_path
        elif xml_path.name.startswith("DFL_04_03_positions_raw_observed_"):
            entry["positions"] = xml_path

    result: list[DFLMatchFiles] = []
    for match_id in sorted(matches):
        entry = matches[match_id]
        if "matchinfo" not in entry:
            continue
        result.append(
            DFLMatchFiles(
                match_id=match_id,
                competition_id=str(entry["competition_id"]),
                matchinfo_path=entry["matchinfo"],  # type: ignore[arg-type]
                events_path=entry.get("events"),  # type: ignore[arg-type]
                positions_path=entry.get("positions"),  # type: ignore[arg-type]
            )
        )
    return result


def inspect_match_metadata(matchinfo_path: str | Path) -> dict[str, object]:
    """Parse DFL `matchinformation` XML into match, pitch, team, player, and referee metadata."""
    path = Path(matchinfo_path)
    root = ET.parse(path).getroot()
    general = root.find(".//General")
    env = root.find(".//Environment")
    other = root.find(".//OtherGameInformation")
    if general is None or env is None:
        raise ValueError(f"Missing General or Environment section in {path}")

    teams: dict[str, dict[str, object]] = {}
    players: dict[str, dict[str, object]] = {}
    for team_el in root.findall(".//Teams/Team"):
        tid = team_el.attrib["TeamId"]
        teams[tid] = {
            "team_id": tid,
            "team_name": team_el.attrib.get("TeamName"),
            "side": team_el.attrib.get("Role"),
            "lineup": team_el.attrib.get("LineUp"),
        }
        for pl in team_el.findall(".//Players/Player"):
            pid = pl.attrib["PersonId"]
            pos = pl.attrib.get("PlayingPosition")
            entity_type = "goalkeeper" if pos == "TW" else "player"
            players[pid] = {
                "person_id": pid,
                "team_id": tid,
                "shirt_number": pl.attrib.get("ShirtNumber"),
                "role": pos,
                "entity_type": entity_type,
                "starting": pl.attrib.get("Starting") == "true",
            }

    referees: dict[str, dict[str, object]] = {}
    for ref in root.findall(".//Referees/Referee"):
        rid = ref.attrib["PersonId"]
        referees[rid] = {
            "person_id": rid,
            "role": ref.attrib.get("Role"),
            "entity_type": "referee",
        }

    return {
        "match_id": general.attrib["MatchId"],
        "competition_id": general.attrib.get("CompetitionId"),
        "competition_name": general.attrib.get("CompetitionName"),
        "season": general.attrib.get("Season"),
        "match_day": general.attrib.get("MatchDay"),
        "match_title": general.attrib.get("MatchTitle"),
        "home_team_id": general.attrib.get("HomeTeamId"),
        "home_team_name": general.attrib.get("HomeTeamName"),
        "guest_team_id": general.attrib.get("GuestTeamId"),
        "guest_team_name": general.attrib.get("GuestTeamName"),
        "result": general.attrib.get("Result"),
        "kickoff_time": general.attrib.get("KickoffTime"),
        "pitch_length_m": float(env.attrib["PitchX"]),
        "pitch_width_m": float(env.attrib["PitchY"]),
        "total_time_first_half_ms": int(other.attrib["TotalTimeFirstHalf"]) if other is not None and "TotalTimeFirstHalf" in other.attrib else None,
        "total_time_second_half_ms": int(other.attrib["TotalTimeSecondHalf"]) if other is not None and "TotalTimeSecondHalf" in other.attrib else None,
        "teams": teams,
        "players": players,
        "referees": referees,
    }


def _parse_iso_epoch(ts: str) -> float:
    return datetime.fromisoformat(ts).timestamp()


def _parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _fmt_float(value: float | None, decimals: int = 4) -> str:
    if value is None:
        return ""
    return f"{value:.{decimals}f}"


def _extract_dfl_event_fields(ev_el: ET.Element) -> dict[str, object] | None:
    children = list(ev_el)
    if not children:
        return None
    top = children[0]
    if top.tag == "Delete":
        return None

    event_type = top.tag
    subtype_parts: list[str] = []
    team_id = top.attrib.get("Team") or top.attrib.get("WinnerTeam") or top.attrib.get("TeamFouled")
    player_id = (
        top.attrib.get("Player")
        or top.attrib.get("Winner")
        or top.attrib.get("PlayerOut")
        or top.attrib.get("PlayerFouled")
    )
    game_section = top.attrib.get("GameSection")

    # Walk direct descendants to extract specific subtype and actor if nested (e.g., KickOff -> Play -> Pass)
    stack = list(top)
    while stack:
        node = stack.pop(0)
        subtype_parts.append(node.tag)
        if team_id is None:
            team_id = node.attrib.get("Team") or node.attrib.get("WinnerTeam")
        if player_id is None:
            player_id = node.attrib.get("Player") or node.attrib.get("Winner")
        if game_section is None:
            game_section = node.attrib.get("GameSection")
        stack = list(node) + stack

    if not subtype_parts and "Type" in top.attrib:
        subtype_parts.append(top.attrib["Type"])
    event_subtype = ":".join(subtype_parts) if subtype_parts else None

    return {
        "event_type": event_type,
        "event_subtype": event_subtype,
        "raw_team_id": team_id,
        "raw_player_id": player_id,
        "game_section": game_section,
        "native_x": _parse_float(ev_el.attrib.get("X-Position")),
        "native_y": _parse_float(ev_el.attrib.get("Y-Position")),
        "event_time": ev_el.attrib.get("EventTime"),
        "source_event_id": ev_el.attrib.get("EventId"),
    }


def normalize_match(
    match_files: DFLMatchFiles,
    out_dir: str | Path,
    *,
    compress: bool = True,
    max_sync_delta_s: float = 0.04,
) -> dict[str, object]:
    """Stream-normalize one DFL/IDSSE match into per-period canonical tracking and events."""
    if match_files.positions_path is None:
        raise FileNotFoundError(f"Missing positions XML for {match_files.match_id}")

    meta = inspect_match_metadata(match_files.matchinfo_path)
    match_id = str(meta["match_id"])
    pitch_l = float(meta["pitch_length_m"])
    pitch_w = float(meta["pitch_width_m"])
    players_meta: dict[str, dict[str, object]] = meta["players"]  # type: ignore[assignment]
    referees_meta: dict[str, dict[str, object]] = meta["referees"]  # type: ignore[assignment]

    match_out = Path(out_dir) / DATASET_NAME / match_id
    match_out.mkdir(parents=True, exist_ok=True)
    ext = ".csv.gz" if compress else ".csv"

    # First pass (fast metadata scan): find per-period start UTC timestamp and Ball frame clock
    # so every FrameSet (regardless of XML ordering) shares the exact period clock.
    period_start_epoch: dict[int, float] = {}
    period_end_epoch: dict[int, float] = {}
    period_frame_clocks: dict[int, tuple[list[float], list[int]]] = {}
    period_fps: dict[int, float] = {}

    cur_period: int | None = None
    cur_is_ball = False
    ball_epochs: dict[int, list[float]] = {}
    ball_frames: dict[int, list[int]] = {}
    fallback_epochs: dict[int, list[float]] = {}
    fallback_frames: dict[int, list[int]] = {}
    recorded_fallback: set[int] = set()
    capturing_fallback = False

    for event, elem in ET.iterparse(match_files.positions_path, events=("start", "end")):
        if event == "start" and elem.tag == "FrameSet":
            gs = elem.attrib.get("GameSection", "")
            cur_period = GAME_SECTION_TO_PERIOD.get(gs)
            cur_is_ball = elem.attrib.get("TeamId") == "BALL"
            if cur_period is not None and not cur_is_ball and cur_period not in recorded_fallback:
                capturing_fallback = True
                fallback_epochs[cur_period] = []
                fallback_frames[cur_period] = []
            else:
                capturing_fallback = False
            if cur_period is not None and cur_is_ball:
                ball_epochs[cur_period] = []
                ball_frames[cur_period] = []
        elif event == "end" and elem.tag == "Frame" and cur_period is not None:
            if cur_is_ball:
                ball_epochs[cur_period].append(_parse_iso_epoch(elem.attrib["T"]))
                ball_frames[cur_period].append(int(elem.attrib["N"]))
            elif capturing_fallback:
                fallback_epochs[cur_period].append(_parse_iso_epoch(elem.attrib["T"]))
                fallback_frames[cur_period].append(int(elem.attrib["N"]))
            elem.clear()
        elif event == "end" and elem.tag == "FrameSet":
            if capturing_fallback and cur_period is not None:
                recorded_fallback.add(cur_period)
            cur_period = None
            cur_is_ball = False
            capturing_fallback = False
            elem.clear()

    all_periods = sorted(set(ball_epochs) | set(fallback_epochs))
    for period in all_periods:
        epochs = ball_epochs.get(period) or fallback_epochs[period]
        frames = ball_frames.get(period) or fallback_frames[period]
        period_frame_clocks[period] = (epochs, frames)
        period_start_epoch[period] = epochs[0]
        period_end_epoch[period] = epochs[-1]
        if len(epochs) >= 2:
            diffs = [epochs[i] - epochs[i - 1] for i in range(1, min(len(epochs), 1000)) if epochs[i] > epochs[i - 1]]
            median_dt = sorted(diffs)[len(diffs) // 2] if diffs else 0.04
            period_fps[period] = round(1.0 / median_dt, 3)
        else:
            period_fps[period] = 25.0

    # Second pass: stream all FrameSets directly to per-period canonical CSV files
    writers: dict[int, StreamingCSVWriter] = {}
    tracking_paths: dict[int, str] = {}
    period_stats: dict[int, dict[str, object]] = {}
    distinct_entities_by_type: dict[str, set[str]] = {}
    distinct_teams: set[str] = set()
    invalid_coord_rows = 0
    out_of_bounds_rows = 0
    total_tracking_rows = 0
    frameset_count = 0
    ball_status_counts: dict[str, int] = {}
    ball_possession_counts: dict[str, int] = {}
    ball_z_native_min: float | None = None
    ball_z_native_max: float | None = None

    try:
        for period in all_periods:
            p_path = match_out / f"tracking_p{period}{ext}"
            tracking_paths[period] = str(p_path)
            w = StreamingCSVWriter(p_path, TRACKING_FIELDS)
            w.__enter__()
            writers[period] = w
            period_stats[period] = {
                "period": period,
                "fps": period_fps[period],
                "frame_count": len(period_frame_clocks[period][1]),
                "frame_min": period_frame_clocks[period][1][0],
                "frame_max": period_frame_clocks[period][1][-1],
                "duration_s": round(period_end_epoch[period] - period_start_epoch[period], 3),
                "rows_written": 0,
            }

        cur_fs_info: dict[str, object] | None = None
        prev_frame_id: int | None = None
        prev_x_m: float | None = None
        prev_y_m: float | None = None
        prev_ts: float | None = None

        half_l = pitch_l / 2.0
        half_w = pitch_w / 2.0
        pitch_l_str = f"{pitch_l:.2f}"
        pitch_w_str = f"{pitch_w:.2f}"

        for event, elem in ET.iterparse(match_files.positions_path, events=("start", "end")):
            if event == "start" and elem.tag == "FrameSet":
                frameset_count += 1
                gs = elem.attrib.get("GameSection", "")
                period = GAME_SECTION_TO_PERIOD.get(gs)
                if period is None or period not in writers:
                    cur_fs_info = None
                    continue
                raw_tid = elem.attrib.get("TeamId", "")
                raw_pid = elem.attrib.get("PersonId", "")
                if raw_tid == "BALL":
                    entity_type = "ball"
                    team_id_ns = ""
                    role = ""
                    jersey = ""
                    entity_id_ns = make_entity_id(DATASET_NAME, match_id, raw_pid or "ball", "ball")
                elif raw_tid == "referee" or raw_pid in referees_meta:
                    entity_type = "referee"
                    team_id_ns = ""
                    role = str(referees_meta.get(raw_pid, {}).get("role") or "")
                    jersey = ""
                    entity_id_ns = make_entity_id(DATASET_NAME, match_id, raw_pid, "referee")
                elif raw_pid in players_meta:
                    pmeta = players_meta[raw_pid]
                    entity_type = str(pmeta["entity_type"])
                    team_id_ns = make_team_id(DATASET_NAME, match_id, raw_tid) or ""
                    role = str(pmeta.get("role") or "")
                    jersey = str(pmeta.get("shirt_number") or "")
                    entity_id_ns = make_entity_id(DATASET_NAME, match_id, raw_pid, entity_type)
                else:
                    entity_type = "other"
                    team_id_ns = make_team_id(DATASET_NAME, match_id, raw_tid) or ""
                    role = ""
                    jersey = ""
                    entity_id_ns = make_entity_id(DATASET_NAME, match_id, raw_pid, "other")

                distinct_entities_by_type.setdefault(entity_type, set()).add(entity_id_ns)
                if team_id_ns:
                    distinct_teams.add(team_id_ns)

                cur_fs_info = {
                    "period": period,
                    "fps": period_fps[period],
                    "fps_str": f"{period_fps[period]:.2f}",
                    "start_epoch": period_start_epoch[period],
                    "entity_id": entity_id_ns,
                    "entity_type": entity_type,
                    "team_id": team_id_ns,
                    "role": role,
                    "jersey": jersey,
                    "raw_pid": raw_pid,
                    "writer": writers[period],
                }
                prev_frame_id = None
                prev_x_m = None
                prev_y_m = None
                prev_ts = None
            elif event == "end" and elem.tag == "Frame" and cur_fs_info is not None:
                attrib = elem.attrib
                frame_id = int(attrib["N"])
                epoch_s = _parse_iso_epoch(attrib["T"])
                ts_s = epoch_s - float(cur_fs_info["start_epoch"])
                nx = _parse_float(attrib.get("X"))
                ny = _parse_float(attrib.get("Y"))
                s_kmh = _parse_float(attrib.get("S"))

                if nx is None or ny is None:
                    invalid_coord_rows += 1
                    x_m = None
                    y_m = None
                    is_obs = "false"
                else:
                    x_m = nx + half_l
                    y_m = half_w - ny
                    is_obs = "true"
                    if not (-5.0 <= x_m <= pitch_l + 5.0 and -5.0 <= y_m <= pitch_w + 5.0):
                        out_of_bounds_rows += 1

                vx_mps: float | None = None
                vy_mps: float | None = None
                if (
                    x_m is not None
                    and y_m is not None
                    and prev_frame_id is not None
                    and frame_id == prev_frame_id + 1
                    and prev_x_m is not None
                    and prev_y_m is not None
                    and prev_ts is not None
                ):
                    dt = ts_s - prev_ts
                    if dt > 0:
                        vx_mps = (x_m - prev_x_m) / dt
                        vy_mps = (y_m - prev_y_m) / dt

                speed_mps = (s_kmh / 3.6) if s_kmh is not None else (
                    math.hypot(vx_mps, vy_mps) if vx_mps is not None and vy_mps is not None else None
                )

                if cur_fs_info["entity_type"] == "ball":
                    z_native = _parse_float(attrib.get("Z"))
                    b_status = attrib.get("BallStatus", "").strip()
                    b_poss = attrib.get("BallPossession", "").strip()
                    if z_native is not None:
                        ball_z_native_min = z_native if ball_z_native_min is None else min(ball_z_native_min, z_native)
                        ball_z_native_max = z_native if ball_z_native_max is None else max(ball_z_native_max, z_native)
                    if b_status:
                        ball_status_counts[b_status] = ball_status_counts.get(b_status, 0) + 1
                    if b_poss:
                        ball_possession_counts[b_poss] = ball_possession_counts.get(b_poss, 0) + 1
                else:
                    z_native = None
                    b_status = ""
                    b_poss = ""

                source_rec_id = f"{cur_fs_info['raw_pid']}:{frame_id}"
                cur_fs_info["writer"].writerow_tuple(
                    (
                        DATASET_NAME,
                        match_id,
                        cur_fs_info["period"],
                        frame_id,
                        f"{ts_s:.4f}",
                        cur_fs_info["fps_str"],
                        cur_fs_info["entity_id"],
                        cur_fs_info["entity_type"],
                        cur_fs_info["team_id"],
                        cur_fs_info["role"],
                        cur_fs_info["jersey"],
                        _fmt_float(nx, 4),
                        _fmt_float(ny, 4),
                        "m",
                        "dfl_center_y_up_m",
                        _fmt_float(x_m, 4),
                        _fmt_float(y_m, 4),
                        pitch_l_str,
                        pitch_w_str,
                        _fmt_float(speed_mps, 4),
                        _fmt_float(vx_mps, 4),
                        _fmt_float(vy_mps, 4),
                        is_obs,
                        source_rec_id,
                        TRANSFORM_DFL_TRACKING_TO_GOALX,
                        _fmt_float(z_native, 4),
                        b_status,
                        b_poss,
                    )
                )
                total_tracking_rows += 1
                prev_frame_id = frame_id
                prev_x_m = x_m
                prev_y_m = y_m
                prev_ts = ts_s
                elem.clear()
            elif event == "end" and elem.tag == "FrameSet":
                cur_fs_info = None
                elem.clear()

        for period, w in writers.items():
            period_stats[period]["rows_written"] = w.rows_written
    finally:
        for w in writers.values():
            w.__exit__(None, None, None)

    # Parse and normalize events
    events_out_path: str | None = None
    event_stats: dict[str, object] = {
        "events_written": 0,
        "deleted_records_skipped": 0,
        "events_synced_to_frame": 0,
        "events_without_frame_match": 0,
        "max_sync_delta_s_observed": None,
    }
    if match_files.events_path is not None and match_files.events_path.exists():
        raw_events = []
        deleted_count = 0
        sync_deltas: list[float] = []
        ev_root = ET.parse(match_files.events_path).getroot()
        for idx, ev_el in enumerate(ev_root.findall("Event")):
            parsed = _extract_dfl_event_fields(ev_el)
            if parsed is None:
                if len(ev_el) and ev_el[0].tag == "Delete":
                    deleted_count += 1
                continue
            ev_time_str = parsed["event_time"]
            ev_epoch = _parse_iso_epoch(str(ev_time_str)) if ev_time_str else None

            # Determine period from tracking UTC spans (with KickOff GameSection fallback)
            period: int | None = None
            gs = parsed.get("game_section")
            if isinstance(gs, str) and gs in GAME_SECTION_TO_PERIOD:
                period = GAME_SECTION_TO_PERIOD[gs]
            if period is None and ev_epoch is not None:
                for p in all_periods:
                    if period_start_epoch[p] - 2.0 <= ev_epoch <= period_end_epoch[p] + 2.0:
                        period = p
                        break

            frame_id_val: int | None = None
            ts_s_val: float | None = None
            if period is not None and ev_epoch is not None and period in period_frame_clocks:
                ts_s_val = ev_epoch - period_start_epoch[period]
                epochs, frames = period_frame_clocks[period]
                pos = bisect.bisect_left(epochs, ev_epoch)
                best_delta = float("inf")
                best_frame = None
                for cand in (pos - 1, pos):
                    if 0 <= cand < len(epochs):
                        d = abs(epochs[cand] - ev_epoch)
                        if d < best_delta:
                            best_delta = d
                            best_frame = frames[cand]
                if best_frame is not None and best_delta <= max_sync_delta_s:
                    frame_id_val = best_frame
                    sync_deltas.append(best_delta)

            nx = parsed["native_x"]
            ny = parsed["native_y"]
            if nx is not None and ny is not None:
                sx_arr, sy_arr = dfl_event_to_goalx(nx, ny, pitch_length_m=pitch_l, pitch_width_m=pitch_w)
                sx_m, sy_m = float(sx_arr), float(sy_arr)
            else:
                sx_m, sy_m = None, None

            raw_pid = parsed["raw_player_id"]
            if raw_pid is not None:
                p_etype = str(players_meta.get(str(raw_pid), {}).get("entity_type", "player"))
                if str(raw_pid) in referees_meta:
                    p_etype = "referee"
                player_ns = make_entity_id(DATASET_NAME, match_id, str(raw_pid), p_etype)
            else:
                player_ns = None

            raw_tid = parsed["raw_team_id"]
            team_ns = make_team_id(DATASET_NAME, match_id, str(raw_tid)) if raw_tid else None
            src_ev_id = str(parsed["source_event_id"] or f"idx_{idx}")

            raw_events.append(
                (
                    period if period is not None else 99,
                    ts_s_val if ts_s_val is not None else 1e9,
                    src_ev_id,
                    {
                        "dataset": DATASET_NAME,
                        "match_id": match_id,
                        "event_id": make_event_id(DATASET_NAME, match_id, src_ev_id),
                        "period": period,
                        "timestamp_s": round(ts_s_val, 4) if ts_s_val is not None else None,
                        "frame_id": frame_id_val,
                        "event_type": parsed["event_type"],
                        "event_subtype": parsed["event_subtype"],
                        "team_id": team_ns,
                        "player_id": player_ns,
                        "start_x_m": round(sx_m, 4) if sx_m is not None else None,
                        "start_y_m": round(sy_m, 4) if sy_m is not None else None,
                        "end_x_m": None,
                        "end_y_m": None,
                        "source_event_id": src_ev_id,
                        "source_record_id": f"{match_files.events_path.name}:{src_ev_id}",
                    },
                )
            )

        raw_events.sort(key=lambda item: (item[0], item[1], item[2]))
        ev_out = match_out / f"events{ext}"
        events_out_path = str(ev_out)
        with StreamingCSVWriter(ev_out, EVENT_FIELDS) as ev_writer:
            for _, _, _, row in raw_events:
                ev_writer.writerow(row)
        event_stats = {
            "events_written": len(raw_events),
            "deleted_records_skipped": deleted_count,
            "events_synced_to_frame": len(sync_deltas),
            "events_without_frame_match": len(raw_events) - len(sync_deltas),
            "max_sync_delta_s_observed": round(max(sync_deltas), 6) if sync_deltas else None,
        }

    report = {
        "dataset": DATASET_NAME,
        "match_id": match_id,
        "competition_name": meta["competition_name"],
        "season": meta["season"],
        "match_title": meta["match_title"],
        "home_team_id": make_team_id(DATASET_NAME, match_id, str(meta["home_team_id"])),
        "guest_team_id": make_team_id(DATASET_NAME, match_id, str(meta["guest_team_id"])),
        "pitch_length_m": pitch_l,
        "pitch_width_m": pitch_w,
        "coordinate_system": coordinate_system_info(),
        "frameset_count": frameset_count,
        "total_tracking_rows": total_tracking_rows,
        "invalid_coord_rows": invalid_coord_rows,
        "out_of_bounds_rows_beyond_5m_margin": out_of_bounds_rows,
        "distinct_teams_in_tracking": sorted(distinct_teams),
        "distinct_entity_counts": {k: len(v) for k, v in sorted(distinct_entities_by_type.items())},
        "ball_attributes": {
            "z_native_unit": "unspecified_in_authoritative_source_docs",
            "z_native_range": [round(ball_z_native_min, 4), round(ball_z_native_max, 4)]
            if ball_z_native_min is not None and ball_z_native_max is not None
            else None,
            "ball_status_counts": ball_status_counts,
            "ball_possession_counts": ball_possession_counts,
        },
        "periods": [period_stats[p] for p in all_periods],
        "events": event_stats,
        "outputs": {
            "tracking_by_period": {str(k): v for k, v in tracking_paths.items()},
            "events": events_out_path,
        },
    }
    write_json(match_out / "integrity_report.json", report)
    return report
