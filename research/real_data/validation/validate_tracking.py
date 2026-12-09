"""Streaming integrity validator for normalized tracking CSV/CSV.GZ files."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loaders.common_schema import TRACKING_FIELDS, VALID_ENTITY_TYPES, write_json


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def validate_tracking_file(path: str | Path, *, sample_stride: int = 10000) -> dict[str, object]:
    """Validate one normalized period tracking file via a single streaming pass."""
    p = Path(path)
    idx_map = {name: i for i, name in enumerate(TRACKING_FIELDS)}
    i_ds = idx_map["dataset"]
    i_mid = idx_map["match_id"]
    i_per = idx_map["period"]
    i_fid = idx_map["frame_id"]
    i_ts = idx_map["timestamp_s"]
    i_eid = idx_map["entity_id"]
    i_et = idx_map["entity_type"]
    i_tid = idx_map["team_id"]
    i_xm = idx_map["x_m"]
    i_ym = idx_map["y_m"]
    i_pl = idx_map["pitch_length_m"]
    i_pw = idx_map["pitch_width_m"]
    i_spd = idx_map["speed_mps"]
    i_obs = idx_map["is_observed"]
    i_ct = idx_map["coordinate_transform_id"]

    row_count = 0
    observed_count = 0
    unobserved_count = 0
    non_finite_coords = 0
    out_of_bounds_5m = 0
    non_monotonic_entity_frames = 0
    non_monotonic_entity_ts = 0
    invalid_entity_types = 0
    ball_with_team_id = 0
    extreme_player_speed_gt_14mps = 0

    entity_last: dict[str, tuple[int, float]] = {}
    entity_types_seen: dict[str, set[str]] = {}
    teams_seen: set[str] = set()
    transforms_seen: set[str] = set()
    periods_seen: set[str] = set()
    x_min = float("inf")
    x_max = float("-inf")
    y_min = float("inf")
    y_max = float("-inf")

    first_row: dict[str, str] | None = None
    last_row_raw: list[str] | None = None
    sampled_rows: list[dict[str, str]] = []

    with _open_text(p) as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        schema_ok = tuple(header or ()) == TRACKING_FIELDS
        if not schema_ok:
            return {"file": str(p), "schema_ok": False, "found_header": header, "expected_header": list(TRACKING_FIELDS)}

        for row in reader:
            row_count += 1
            if first_row is None:
                first_row = dict(zip(TRACKING_FIELDS, row))
            last_row_raw = row
            if len(sampled_rows) < 100 and (row_count == 1 or row_count % sample_stride == 0):
                sampled_rows.append(dict(zip(TRACKING_FIELDS, row)))

            periods_seen.add(row[i_per])
            transforms_seen.add(row[i_ct])
            eid = row[i_eid]
            etype = row[i_et]
            tid = row[i_tid]
            if etype not in VALID_ENTITY_TYPES:
                invalid_entity_types += 1
            entity_types_seen.setdefault(etype, set()).add(eid)
            if tid:
                teams_seen.add(tid)
                if etype == "ball":
                    ball_with_team_id += 1

            fid = int(row[i_fid])
            ts = float(row[i_ts])
            prev = entity_last.get(eid)
            if prev is not None:
                if fid <= prev[0]:
                    non_monotonic_entity_frames += 1
                if ts < prev[1] - 1e-6:
                    non_monotonic_entity_ts += 1
            entity_last[eid] = (fid, ts)

            if row[i_obs] == "true":
                observed_count += 1
                try:
                    xm = float(row[i_xm])
                    ym = float(row[i_ym])
                    pl = float(row[i_pl])
                    pw = float(row[i_pw])
                except ValueError:
                    non_finite_coords += 1
                    continue
                if not (math.isfinite(xm) and math.isfinite(ym)):
                    non_finite_coords += 1
                else:
                    if xm < x_min:
                        x_min = xm
                    if xm > x_max:
                        x_max = xm
                    if ym < y_min:
                        y_min = ym
                    if ym > y_max:
                        y_max = ym
                    if not (-5.0 <= xm <= pl + 5.0 and -5.0 <= ym <= pw + 5.0):
                        out_of_bounds_5m += 1
                if row[i_spd] and etype in ("player", "goalkeeper"):
                    spd = float(row[i_spd])
                    if spd > 14.0:
                        extreme_player_speed_gt_14mps += 1
            else:
                unobserved_count += 1

    last_row = dict(zip(TRACKING_FIELDS, last_row_raw)) if last_row_raw is not None else None
    passed = (
        schema_ok
        and row_count > 0
        and non_finite_coords == 0
        and non_monotonic_entity_frames == 0
        and non_monotonic_entity_ts == 0
        and invalid_entity_types == 0
        and ball_with_team_id == 0
        and len(periods_seen) == 1
    )

    return {
        "file": str(p),
        "schema_ok": schema_ok,
        "passed": passed,
        "row_count": row_count,
        "observed_rows": observed_count,
        "unobserved_rows": unobserved_count,
        "periods_seen": sorted(periods_seen),
        "transforms_seen": sorted(transforms_seen),
        "distinct_entity_counts": {k: len(v) for k, v in sorted(entity_types_seen.items())},
        "entity_ids": sorted(entity_last.keys()),
        "teams_seen": sorted(teams_seen),
        "x_m_range": [round(x_min, 3), round(x_max, 3)] if observed_count else None,
        "y_m_range": [round(y_min, 3), round(y_max, 3)] if observed_count else None,
        "non_finite_coords": non_finite_coords,
        "out_of_bounds_beyond_5m": out_of_bounds_5m,
        "non_monotonic_entity_frames": non_monotonic_entity_frames,
        "non_monotonic_entity_ts": non_monotonic_entity_ts,
        "invalid_entity_types": invalid_entity_types,
        "ball_with_team_id": ball_with_team_id,
        "extreme_player_speed_gt_14mps": extreme_player_speed_gt_14mps,
        "first_row": first_row,
        "last_row": last_row,
        "deterministic_sample_count": len(sampled_rows),
        "deterministic_sample_preview": sampled_rows[:3],
    }


def validate_normalized_root(normalized_root: str | Path, out_json: str | Path | None = None) -> dict[str, object]:
    """Validate all normalized tracking files across datasets and check cross-match ID uniqueness."""
    root = Path(normalized_root)
    files = sorted(root.glob("*/*/tracking_p*.csv*"))
    per_file = []
    entity_to_matches: dict[str, set[str]] = {}

    for f in files:
        rep = validate_tracking_file(f)
        match_key = f"{f.parents[1].name}/{f.parent.name}"
        for eid in rep.pop("entity_ids", []):
            entity_to_matches.setdefault(eid, set()).add(match_key)
        per_file.append(rep)
        print(
            f"[ValidateTracking] {match_key}/{f.name}: passed={rep['passed']} "
            f"rows={rep['row_count']:,} x={rep['x_m_range']} y={rep['y_m_range']} "
            f"non_mono={rep['non_monotonic_entity_frames']} oob5m={rep['out_of_bounds_beyond_5m']}",
            flush=True,
        )

    collisions = {eid: sorted(ms) for eid, ms in entity_to_matches.items() if len(ms) > 1}
    summary = {
        "normalized_root": str(root),
        "files_checked": len(per_file),
        "all_files_passed": all(r["passed"] for r in per_file) and len(per_file) > 0,
        "cross_match_entity_id_collisions": len(collisions),
        "collision_examples": dict(list(collisions.items())[:5]),
        "total_tracking_rows_validated": sum(r["row_count"] for r in per_file),
        "files": per_file,
    }
    if out_json:
        write_json(out_json, summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Validate normalized tracking files.")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out", default="data/external/normalized/verification/tracking_validation.json")
    a = p.parse_args()
    summary = validate_normalized_root(a.normalized_root, a.out)
    print(
        json.dumps(
            {
                "files_checked": summary["files_checked"],
                "all_files_passed": summary["all_files_passed"],
                "cross_match_entity_id_collisions": summary["cross_match_entity_id_collisions"],
                "total_tracking_rows_validated": summary["total_tracking_rows_validated"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
