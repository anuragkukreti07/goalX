"""Validate normalized event files and verify every matched tracking frame & timestamp."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loaders.common_schema import BASE_TRACKING_FIELDS, EVENT_FIELDS, TRACKING_FIELDS, write_json


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _parse_int(val: str) -> int | None:
    try:
        return int(val)
    except ValueError:
        return None


def _parse_finite_float(val: str) -> float | None:
    try:
        f = float(val)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def _load_tracking_frame_clocks(
    match_dir: Path,
) -> tuple[dict[int, dict[int, float]], dict[int, tuple[float, float]], tuple[float, float]]:
    """Build per-period {frame_id: timestamp_s} maps and period timestamp bounds via streaming."""
    clocks: dict[int, dict[int, float]] = {}
    bounds: dict[int, tuple[float, float]] = {}
    pitch_dims: tuple[float, float] = (105.0, 68.0)

    i_per = BASE_TRACKING_FIELDS.index("period")
    i_fid = BASE_TRACKING_FIELDS.index("frame_id")
    i_ts = BASE_TRACKING_FIELDS.index("timestamp_s")
    i_pl = BASE_TRACKING_FIELDS.index("pitch_length_m")
    i_pw = BASE_TRACKING_FIELDS.index("pitch_width_m")

    for tpath in sorted(match_dir.glob("tracking_p*.csv*")):
        with _open_text(tpath) as f:
            reader = csv.reader(f)
            hdr = next(reader, None)
            if hdr is None or tuple(hdr) not in (TRACKING_FIELDS, BASE_TRACKING_FIELDS):
                continue
            for row in reader:
                if len(row) < len(BASE_TRACKING_FIELDS):
                    continue
                per = int(row[i_per])
                fid = int(row[i_fid])
                ts = float(row[i_ts])
                p_map = clocks.setdefault(per, {})
                if fid not in p_map:
                    p_map[fid] = ts
                if per not in bounds:
                    bounds[per] = (ts, ts)
                    pitch_dims = (float(row[i_pl]), float(row[i_pw]))
                else:
                    lo, hi = bounds[per]
                    if ts < lo:
                        lo = ts
                    if ts > hi:
                        hi = ts
                    bounds[per] = (lo, hi)
    return clocks, bounds, pitch_dims


def validate_match_events(
    match_dir: str | Path,
    *,
    max_sync_tolerance_s: float = 0.04,
    coord_margin_m: float = 10.0,
    max_sync_examples_per_period: int = 4,
) -> dict[str, object]:
    """Validate every event record and verify all frame-synchronized events against tracking."""
    mdir = Path(match_dir)
    ev_candidates = list(mdir.glob("events.csv*"))
    if not ev_candidates:
        return {
            "match_dir": str(mdir),
            "passed": False,
            "hard_failures": ["events_file_missing"],
            "warnings": [],
        }
    ev_path = ev_candidates[0]

    clocks, period_bounds, (pitch_l, pitch_w) = _load_tracking_frame_clocks(mdir)

    hard_failures: list[str] = []
    warnings: list[str] = []

    row_count = 0
    malformed_row_width = 0
    missing_required_fields = 0
    invalid_period_rows = 0
    invalid_timestamp_rows = 0
    invalid_frame_id_rows = 0
    non_finite_or_half_pair_coords = 0
    oob_coords = 0
    non_monotonic_within_period = 0

    frame_id_populated_events = 0
    frame_matched_events = 0
    tolerance_compliant_events = 0
    missing_matched_frames = 0
    sync_tolerance_violations = 0
    max_abs_time_delta_s: float | None = None

    unsynced_breakdown = {
        "pre_period_start": 0,
        "post_period_end": 0,
        "inter_period_or_no_period": 0,
        "in_span_unmatched": 0,
    }
    event_types: dict[str, int] = {}
    last_ts_by_period: dict[int, float] = {}
    diagnostic_candidates_by_period: dict[int, list[dict[str, str]]] = {}

    with _open_text(ev_path) as f:
        reader = csv.reader(f)
        header = next(reader, None)
        schema_ok = tuple(header or ()) == EVENT_FIELDS
        if not schema_ok:
            return {
                "match_dir": str(mdir),
                "passed": False,
                "schema_ok": False,
                "hard_failures": ["schema_header_mismatch"],
                "warnings": [],
                "found_header": header,
            }

        for raw_row in reader:
            row_count += 1
            if len(raw_row) != len(EVENT_FIELDS):
                malformed_row_width += 1
                continue

            r = dict(zip(EVENT_FIELDS, raw_row))
            if not (r["dataset"] and r["match_id"] and r["event_id"] and r["event_type"] and r["source_event_id"]):
                missing_required_fields += 1

            et = r["event_type"] or "unknown"
            event_types[et] = event_types.get(et, 0) + 1

            # Period validation
            period: int | None = None
            if r["period"] != "":
                period = _parse_int(r["period"])
                if period is None or period <= 0:
                    invalid_period_rows += 1
                    period = None

            # Timestamp validation
            ts: float | None = None
            if r["timestamp_s"] != "":
                ts = _parse_finite_float(r["timestamp_s"])
                if ts is None:
                    invalid_timestamp_rows += 1

            # Monotonicity within period
            if period is not None and ts is not None:
                if period in last_ts_by_period and ts < last_ts_by_period[period] - 1e-6:
                    non_monotonic_within_period += 1
                last_ts_by_period[period] = ts

            # Coordinates validation (optional paired finite + bounds)
            for kx, ky in (("start_x_m", "start_y_m"), ("end_x_m", "end_y_m")):
                sx, sy = r[kx], r[ky]
                if (sx == "") != (sy == ""):
                    non_finite_or_half_pair_coords += 1
                elif sx != "" and sy != "":
                    xv = _parse_finite_float(sx)
                    yv = _parse_finite_float(sy)
                    if xv is None or yv is None:
                        non_finite_or_half_pair_coords += 1
                    elif not (-coord_margin_m <= xv <= pitch_l + coord_margin_m and -coord_margin_m <= yv <= pitch_w + coord_margin_m):
                        oob_coords += 1

            # Frame synchronization validation
            if r["frame_id"] != "":
                fid = _parse_int(r["frame_id"])
                if fid is None:
                    invalid_frame_id_rows += 1
                else:
                    frame_id_populated_events += 1
                    if period is None or period not in clocks or fid not in clocks[period]:
                        missing_matched_frames += 1
                    else:
                        frame_matched_events += 1
                        trk_ts = clocks[period][fid]
                        if ts is None:
                            invalid_timestamp_rows += 1
                        else:
                            delta = abs(ts - trk_ts)
                            if max_abs_time_delta_s is None or delta > max_abs_time_delta_s:
                                max_abs_time_delta_s = delta
                            if delta > max_sync_tolerance_s + 1e-9:
                                sync_tolerance_violations += 1
                            else:
                                tolerance_compliant_events += 1
                        if (
                            r["player_id"]
                            and r["start_x_m"]
                            and r["start_y_m"]
                            and r["event_type"] in ("Play", "PASS", "ThrowIn", "ShotAtGoal", "SHOT")
                        ):
                            diagnostic_candidates_by_period.setdefault(period, []).append(r)
            else:
                if period is None or period not in period_bounds or ts is None:
                    unsynced_breakdown["inter_period_or_no_period"] += 1
                else:
                    p_lo, p_hi = period_bounds[period]
                    if ts < p_lo - max_sync_tolerance_s:
                        unsynced_breakdown["pre_period_start"] += 1
                    elif ts > p_hi + max_sync_tolerance_s:
                        unsynced_breakdown["post_period_end"] += 1
                    else:
                        unsynced_breakdown["in_span_unmatched"] += 1

    unsynced_events = sum(unsynced_breakdown.values())
    sync_coverage = (frame_matched_events / row_count) if row_count > 0 else 0.0
    tolerance_sync_coverage = (tolerance_compliant_events / row_count) if row_count > 0 else 0.0

    # Build hard_failures vs warnings
    if row_count == 0:
        hard_failures.append("zero_events")
    if malformed_row_width > 0:
        hard_failures.append(f"malformed_row_width:{malformed_row_width}")
    if missing_required_fields > 0:
        hard_failures.append(f"missing_required_fields:{missing_required_fields}")
    if invalid_period_rows > 0:
        hard_failures.append(f"invalid_period_rows:{invalid_period_rows}")
    if invalid_timestamp_rows > 0:
        hard_failures.append(f"invalid_timestamp_rows:{invalid_timestamp_rows}")
    if invalid_frame_id_rows > 0:
        hard_failures.append(f"invalid_frame_id_rows:{invalid_frame_id_rows}")
    if non_finite_or_half_pair_coords > 0:
        hard_failures.append(f"non_finite_or_half_pair_coords:{non_finite_or_half_pair_coords}")
    if oob_coords > 0:
        hard_failures.append(f"out_of_bounds_coords:{oob_coords}")
    if non_monotonic_within_period > 0:
        hard_failures.append(f"non_monotonic_within_period:{non_monotonic_within_period}")
    if missing_matched_frames > 0:
        hard_failures.append(f"missing_matched_frames:{missing_matched_frames}")
    if sync_tolerance_violations > 0:
        hard_failures.append(f"sync_tolerance_violations:{sync_tolerance_violations}")

    if unsynced_breakdown["in_span_unmatched"] > 0:
        warnings.append(f"in_span_unmatched_events:{unsynced_breakdown['in_span_unmatched']}")
    boundary_unsynced = (
        unsynced_breakdown["pre_period_start"]
        + unsynced_breakdown["post_period_end"]
        + unsynced_breakdown["inter_period_or_no_period"]
    )
    if boundary_unsynced > 0:
        warnings.append(f"legitimate_boundary_or_halftime_unsynced:{boundary_unsynced}")

    # Diagnostic spatial samples across all periods (never hard-failed due to human coding latency)
    sync_examples = []
    i_fid = BASE_TRACKING_FIELDS.index("frame_id")
    i_ts = BASE_TRACKING_FIELDS.index("timestamp_s")
    i_eid = BASE_TRACKING_FIELDS.index("entity_id")
    i_et = BASE_TRACKING_FIELDS.index("entity_type")
    i_xm = BASE_TRACKING_FIELDS.index("x_m")
    i_ym = BASE_TRACKING_FIELDS.index("y_m")
    i_obs = BASE_TRACKING_FIELDS.index("is_observed")

    for per in sorted(diagnostic_candidates_by_period):
        cands = diagnostic_candidates_by_period[per]
        if not cands:
            continue
        step = max(1, len(cands) // max_sync_examples_per_period)
        selected = cands[::step][:max_sync_examples_per_period]
        targets = {(r["frame_id"], r["player_id"]): r for r in selected}
        target_frames = {r["frame_id"] for r in selected}
        p_files = list(mdir.glob(f"tracking_p{per}.csv*"))
        if not p_files:
            continue

        found_player: dict[tuple[str, str], tuple[float, float, float]] = {}
        found_ball: dict[str, tuple[float, float, float]] = {}
        with _open_text(p_files[0]) as ft:
            tr = csv.reader(ft)
            next(tr, None)
            for row in tr:
                if len(row) < len(BASE_TRACKING_FIELDS):
                    continue
                fid_s = row[i_fid]
                if fid_s not in target_frames or row[i_obs] != "true":
                    continue
                eid = row[i_eid]
                if (fid_s, eid) in targets:
                    found_player[(fid_s, eid)] = (float(row[i_xm]), float(row[i_ym]), float(row[i_ts]))
                if row[i_et] == "ball":
                    found_ball[fid_s] = (float(row[i_xm]), float(row[i_ym]), float(row[i_ts]))

        for r in selected:
            key = (r["frame_id"], r["player_id"])
            ex, ey = float(r["start_x_m"]), float(r["start_y_m"])
            ev_ts = float(r["timestamp_s"])
            rec: dict[str, object] = {
                "period": per,
                "event_id": r["event_id"],
                "event_type": r["event_type"],
                "frame_id": int(r["frame_id"]),
                "event_timestamp_s": ev_ts,
                "event_xy_m": [round(ex, 2), round(ey, 2)],
                "player_id": r["player_id"],
            }
            if key in found_player:
                px, py, pts = found_player[key]
                rec["player_tracking_xy_m"] = [round(px, 2), round(py, 2)]
                rec["player_distance_m"] = round(math.hypot(ex - px, ey - py), 3)
                rec["time_delta_s"] = round(abs(ev_ts - pts), 4)
            if r["frame_id"] in found_ball:
                bx, by, _ = found_ball[r["frame_id"]]
                rec["ball_tracking_xy_m"] = [round(bx, 2), round(by, 2)]
                rec["ball_distance_m"] = round(math.hypot(ex - bx, ey - by), 3)
            sync_examples.append(rec)

    player_dists = [e["player_distance_m"] for e in sync_examples if "player_distance_m" in e]
    passed = len(hard_failures) == 0

    return {
        "match_dir": str(mdir),
        "dataset": mdir.parent.name,
        "match_id": mdir.name,
        "passed": passed,
        "schema_ok": schema_ok,
        "hard_failures": hard_failures,
        "warnings": warnings,
        "max_sync_tolerance_s": max_sync_tolerance_s,
        "event_count": row_count,
        "frame_id_populated_events": frame_id_populated_events,
        "frame_matched_events": frame_matched_events,
        "tolerance_compliant_events": tolerance_compliant_events,
        "synced_events": frame_matched_events,
        "unsynced_events": unsynced_events,
        "sync_coverage": round(sync_coverage, 6),
        "tolerance_sync_coverage": round(tolerance_sync_coverage, 6),
        "unsynced_breakdown": unsynced_breakdown,
        "missing_matched_frames": missing_matched_frames,
        "sync_tolerance_violations": sync_tolerance_violations,
        "max_abs_time_delta_s": round(max_abs_time_delta_s, 6) if max_abs_time_delta_s is not None else None,
        "malformed_row_width": malformed_row_width,
        "missing_required_fields": missing_required_fields,
        "invalid_period_rows": invalid_period_rows,
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "invalid_frame_id_rows": invalid_frame_id_rows,
        "non_finite_or_half_pair_coords": non_finite_or_half_pair_coords,
        "oob_coords": oob_coords,
        "non_monotonic_within_period": non_monotonic_within_period,
        "top_event_types": dict(sorted(event_types.items(), key=lambda kv: -kv[1])[:8]),
        "diagnostic_median_sync_player_distance_m": round(sorted(player_dists)[len(player_dists) // 2], 3) if player_dists else None,
        "diagnostic_sync_examples": sync_examples,
    }


def validate_all_events(
    normalized_root: str | Path,
    out_json: str | Path | None = None,
    *,
    max_sync_tolerance_s: float = 0.04,
) -> dict[str, object]:
    root = Path(normalized_root)
    match_dirs = sorted(p.parent for p in root.glob("*/*/events.csv*"))
    reports = []
    for mdir in match_dirs:
        rep = validate_match_events(mdir, max_sync_tolerance_s=max_sync_tolerance_s)
        reports.append(rep)
        print(
            f"[ValidateEvents] {rep['dataset']}/{rep['match_id']}: passed={rep['passed']} "
            f"events={rep['event_count']} synced={rep['synced_events']} "
            f"cov={rep['sync_coverage']:.4f} max_dt={rep['max_abs_time_delta_s']} "
            f"hard_fail={rep['hard_failures']} warn={rep['warnings']}",
            flush=True,
        )

    summary = {
        "normalized_root": str(root),
        "max_sync_tolerance_s": max_sync_tolerance_s,
        "matches_checked": len(reports),
        "all_matches_passed": all(r["passed"] for r in reports) and len(reports) > 0,
        "total_events_validated": sum(r["event_count"] for r in reports),
        "total_synced_events": sum(r["synced_events"] for r in reports),
        "total_unsynced_events": sum(r["unsynced_events"] for r in reports),
        "matches": reports,
    }
    if out_json:
        write_json(out_json, summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Validate normalized events and tracking synchronization.")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out", default="data/external/normalized/verification/events_validation.json")
    p.add_argument("--max-sync-tolerance-s", type=float, default=0.04)
    a = p.parse_args()
    summary = validate_all_events(a.normalized_root, a.out, max_sync_tolerance_s=a.max_sync_tolerance_s)
    print(
        json.dumps(
            {
                "matches_checked": summary["matches_checked"],
                "all_matches_passed": summary["all_matches_passed"],
                "total_events_validated": summary["total_events_validated"],
                "total_synced_events": summary["total_synced_events"],
                "total_unsynced_events": summary["total_unsynced_events"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
