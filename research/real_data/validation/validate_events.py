"""Validate normalized event files and cross-check event-to-tracking synchronization."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loaders.common_schema import EVENT_FIELDS, TRACKING_FIELDS, write_json


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def validate_match_events(match_dir: str | Path, *, max_sync_examples: int = 5) -> dict[str, object]:
    """Validate one match's normalized events and verify tracking coordinate alignment."""
    mdir = Path(match_dir)
    ev_candidates = list(mdir.glob("events.csv*"))
    if not ev_candidates:
        return {"match_dir": str(mdir), "passed": False, "error": "events file missing"}
    ev_path = ev_candidates[0]

    rows: list[dict[str, str]] = []
    with _open_text(ev_path) as f:
        reader = csv.reader(f)
        header = next(reader, None)
        schema_ok = tuple(header or ()) == EVENT_FIELDS
        if not schema_ok:
            return {"match_dir": str(mdir), "passed": False, "schema_ok": False, "found_header": header}
        for r in reader:
            rows.append(dict(zip(EVENT_FIELDS, r)))

    non_finite_coords = 0
    oob_coords = 0
    synced_rows = 0
    unsynced_rows = 0
    event_types: dict[str, int] = {}
    candidate_sync: list[dict[str, str]] = []
    non_monotonic_within_period = 0
    last_ts_by_period: dict[str, float] = {}

    for r in rows:
        et = r["event_type"] or "unknown"
        event_types[et] = event_types.get(et, 0) + 1
        p = r["period"]
        if p and r["timestamp_s"]:
            ts = float(r["timestamp_s"])
            if p in last_ts_by_period and ts < last_ts_by_period[p] - 1e-6:
                non_monotonic_within_period += 1
            last_ts_by_period[p] = ts

        if r["frame_id"]:
            synced_rows += 1
        else:
            unsynced_rows += 1

        for kx, ky in (("start_x_m", "start_y_m"), ("end_x_m", "end_y_m")):
            if r[kx] and r[ky]:
                x, y = float(r[kx]), float(r[ky])
                if not (math.isfinite(x) and math.isfinite(y)):
                    non_finite_coords += 1
                elif not (-10.0 <= x <= 115.0 and -10.0 <= y <= 78.0):
                    oob_coords += 1

        if (
            r["period"] == "1"
            and r["frame_id"]
            and r["player_id"]
            and r["start_x_m"]
            and r["start_y_m"]
            and r["event_type"] in ("Play", "PASS", "ThrowIn", "ShotAtGoal", "SHOT")
        ):
            candidate_sync.append(r)

    # Pick up to `max_sync_examples` deterministically spaced events in Period 1 and match against tracking_p1
    sync_examples = []
    if candidate_sync:
        step = max(1, len(candidate_sync) // max_sync_examples)
        selected = candidate_sync[::step][:max_sync_examples]
        targets = {(r["frame_id"], r["player_id"]): r for r in selected}
        target_frames = {r["frame_id"] for r in selected}
        p1_candidates = list(mdir.glob("tracking_p1.csv*"))
        if p1_candidates:
            i_fid = TRACKING_FIELDS.index("frame_id")
            i_ts = TRACKING_FIELDS.index("timestamp_s")
            i_eid = TRACKING_FIELDS.index("entity_id")
            i_et = TRACKING_FIELDS.index("entity_type")
            i_xm = TRACKING_FIELDS.index("x_m")
            i_ym = TRACKING_FIELDS.index("y_m")
            i_obs = TRACKING_FIELDS.index("is_observed")

            found_player: dict[tuple[str, str], tuple[float, float, float]] = {}
            found_ball: dict[str, tuple[float, float, float]] = {}
            with _open_text(p1_candidates[0]) as ft:
                tr = csv.reader(ft)
                next(tr, None)
                for row in tr:
                    fid = row[i_fid]
                    if fid not in target_frames or row[i_obs] != "true":
                        continue
                    eid = row[i_eid]
                    if (fid, eid) in targets:
                        found_player[(fid, eid)] = (float(row[i_xm]), float(row[i_ym]), float(row[i_ts]))
                    if row[i_et] == "ball":
                        found_ball[fid] = (float(row[i_xm]), float(row[i_ym]), float(row[i_ts]))

            for r in selected:
                key = (r["frame_id"], r["player_id"])
                ex, ey = float(r["start_x_m"]), float(r["start_y_m"])
                ev_ts = float(r["timestamp_s"])
                rec: dict[str, object] = {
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
    passed = schema_ok and len(rows) > 0 and non_finite_coords == 0 and synced_rows > 0

    return {
        "match_dir": str(mdir),
        "dataset": mdir.parent.name,
        "match_id": mdir.name,
        "passed": passed,
        "schema_ok": schema_ok,
        "event_count": len(rows),
        "synced_events": synced_rows,
        "unsynced_events": unsynced_rows,
        "non_finite_coords": non_finite_coords,
        "oob_coords": oob_coords,
        "non_monotonic_within_period": non_monotonic_within_period,
        "top_event_types": dict(sorted(event_types.items(), key=lambda kv: -kv[1])[:8]),
        "median_sync_player_distance_m": round(sorted(player_dists)[len(player_dists) // 2], 3) if player_dists else None,
        "sync_examples": sync_examples,
    }


def validate_all_events(normalized_root: str | Path, out_json: str | Path | None = None) -> dict[str, object]:
    root = Path(normalized_root)
    match_dirs = sorted(p.parent for p in root.glob("*/*/events.csv*"))
    reports = []
    for mdir in match_dirs:
        rep = validate_match_events(mdir)
        reports.append(rep)
        print(
            f"[ValidateEvents] {rep['dataset']}/{rep['match_id']}: passed={rep['passed']} "
            f"events={rep['event_count']} synced={rep['synced_events']} "
            f"med_player_dist_m={rep['median_sync_player_distance_m']}",
            flush=True,
        )

    summary = {
        "normalized_root": str(root),
        "matches_checked": len(reports),
        "all_matches_passed": all(r["passed"] for r in reports) and len(reports) > 0,
        "total_events_validated": sum(r["event_count"] for r in reports),
        "matches": reports,
    }
    if out_json:
        write_json(out_json, summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Validate normalized events and tracking synchronization.")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out", default="data/external/normalized/verification/events_validation.json")
    a = p.parse_args()
    summary = validate_all_events(a.normalized_root, a.out)
    print(
        json.dumps(
            {
                "matches_checked": summary["matches_checked"],
                "all_matches_passed": summary["all_matches_passed"],
                "total_events_validated": summary["total_events_validated"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
