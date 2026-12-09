"""Hardened streaming integrity validator for normalized tracking CSV/CSV.GZ files."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loaders.common_schema import (
    BASE_TRACKING_FIELDS,
    TRACKING_FIELDS,
    VALID_ENTITY_TYPES,
    write_json,
)


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _parse_finite_float(val: str) -> float | None:
    try:
        f = float(val)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def validate_tracking_file(
    path: str | Path,
    *,
    sample_stride: int = 10000,
    warn_oob_margin_m: float = 5.0,
    hard_oob_margin_m: float = 50.0,
    warn_player_speed_mps: float = 14.0,
    require_latest_schema: bool = False,
) -> dict[str, object]:
    """Validate one normalized period tracking file via a single streaming pass."""
    p = Path(path)

    with _open_text(p) as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        header_tuple = tuple(header or ())

        if header_tuple == TRACKING_FIELDS:
            active_fields = TRACKING_FIELDS
            schema_version = "v1.2_with_native_ball_attrs"
        elif not require_latest_schema and header_tuple == BASE_TRACKING_FIELDS:
            active_fields = BASE_TRACKING_FIELDS
            schema_version = "v1.0_base_25col"
        else:
            return {
                "file": str(p),
                "schema_ok": False,
                "passed": False,
                "hard_failures": ["schema_header_mismatch"],
                "warnings": [],
                "found_header": header,
                "expected_header": list(TRACKING_FIELDS),
            }

        expected_width = len(active_fields)
        has_ball_attrs = schema_version == "v1.2_with_native_ball_attrs"
        idx_map = {name: i for i, name in enumerate(active_fields)}

        i_ds = idx_map["dataset"]
        i_mid = idx_map["match_id"]
        i_per = idx_map["period"]
        i_fid = idx_map["frame_id"]
        i_ts = idx_map["timestamp_s"]
        i_fps = idx_map["fps"]
        i_eid = idx_map["entity_id"]
        i_et = idx_map["entity_type"]
        i_tid = idx_map["team_id"]
        i_nx = idx_map["native_x"]
        i_ny = idx_map["native_y"]
        i_nu = idx_map["native_unit"]
        i_ncs = idx_map["native_coordinate_system"]
        i_xm = idx_map["x_m"]
        i_ym = idx_map["y_m"]
        i_pl = idx_map["pitch_length_m"]
        i_pw = idx_map["pitch_width_m"]
        i_spd = idx_map["speed_mps"]
        i_vx = idx_map["vx_mps"]
        i_vy = idx_map["vy_mps"]
        i_obs = idx_map["is_observed"]
        i_src = idx_map["source_record_id"]
        i_ct = idx_map["coordinate_transform_id"]
        i_zn = idx_map.get("z_native")

        row_count = 0
        observed_count = 0
        unobserved_count = 0

        # Hard-failure counters
        malformed_row_width = 0
        missing_required_fields = 0
        invalid_required_numeric = 0
        invalid_is_observed = 0
        observed_missing_or_nonfinite_pos = 0
        unobserved_has_position = 0
        non_finite_optional_kinematics = 0
        negative_speed_rows = 0
        non_finite_z_native = 0
        hard_out_of_bounds_50m = 0
        non_monotonic_entity_frames = 0
        non_monotonic_entity_ts = 0
        invalid_entity_types = 0
        ball_with_team_id = 0

        # Warning counters (plausible run-off or raw optical glitches preserved verbatim)
        warn_out_of_bounds_5m = 0
        oob_by_entity: Counter[str] = Counter()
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

        for row in reader:
            row_count += 1
            if len(row) != expected_width:
                malformed_row_width += 1
                continue

            if first_row is None:
                first_row = dict(zip(active_fields, row))
            last_row_raw = row
            if len(sampled_rows) < 100 and (row_count == 1 or row_count % sample_stride == 0):
                sampled_rows.append(dict(zip(active_fields, row)))

            if not (
                row[i_ds]
                and row[i_mid]
                and row[i_per]
                and row[i_fid]
                and row[i_ts]
                and row[i_fps]
                and row[i_eid]
                and row[i_et]
                and row[i_nu]
                and row[i_ncs]
                and row[i_pl]
                and row[i_pw]
                and row[i_src]
                and row[i_ct]
            ):
                missing_required_fields += 1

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

            try:
                fid = int(row[i_fid])
                per_int = int(row[i_per])
            except ValueError:
                invalid_required_numeric += 1
                continue
            ts = _parse_finite_float(row[i_ts])
            fps_v = _parse_finite_float(row[i_fps])
            pl = _parse_finite_float(row[i_pl])
            pw = _parse_finite_float(row[i_pw])
            if per_int <= 0 or ts is None or fps_v is None or fps_v <= 0 or pl is None or pl <= 0 or pw is None or pw <= 0:
                invalid_required_numeric += 1
                continue

            prev = entity_last.get(eid)
            if prev is not None:
                if fid <= prev[0]:
                    non_monotonic_entity_frames += 1
                if ts < prev[1] - 1e-6:
                    non_monotonic_entity_ts += 1
            entity_last[eid] = (fid, ts)

            # Optional kinematics validation
            spd_v: float | None = None
            if row[i_spd] != "":
                spd_v = _parse_finite_float(row[i_spd])
                if spd_v is None:
                    non_finite_optional_kinematics += 1
                elif spd_v < 0:
                    negative_speed_rows += 1
            for col_i in (i_vx, i_vy):
                if row[col_i] != "":
                    if _parse_finite_float(row[col_i]) is None:
                        non_finite_optional_kinematics += 1

            if has_ball_attrs and i_zn is not None and row[i_zn] != "":
                if _parse_finite_float(row[i_zn]) is None:
                    non_finite_z_native += 1

            obs_val = row[i_obs]
            if obs_val == "true":
                observed_count += 1
                nx = _parse_finite_float(row[i_nx]) if row[i_nx] != "" else None
                ny = _parse_finite_float(row[i_ny]) if row[i_ny] != "" else None
                xm = _parse_finite_float(row[i_xm]) if row[i_xm] != "" else None
                ym = _parse_finite_float(row[i_ym]) if row[i_ym] != "" else None
                if nx is None or ny is None or xm is None or ym is None:
                    observed_missing_or_nonfinite_pos += 1
                else:
                    if xm < x_min:
                        x_min = xm
                    if xm > x_max:
                        x_max = xm
                    if ym < y_min:
                        y_min = ym
                    if ym > y_max:
                        y_max = ym
                    if not (-hard_oob_margin_m <= xm <= pl + hard_oob_margin_m and -hard_oob_margin_m <= ym <= pw + hard_oob_margin_m):
                        hard_out_of_bounds_50m += 1
                    elif not (-warn_oob_margin_m <= xm <= pl + warn_oob_margin_m and -warn_oob_margin_m <= ym <= pw + warn_oob_margin_m):
                        warn_out_of_bounds_5m += 1
                        oob_by_entity[eid] += 1
                if spd_v is not None and etype in ("player", "goalkeeper") and spd_v > warn_player_speed_mps:
                    extreme_player_speed_gt_14mps += 1
            elif obs_val == "false":
                unobserved_count += 1
                if row[i_nx] != "" or row[i_ny] != "" or row[i_xm] != "" or row[i_ym] != "":
                    unobserved_has_position += 1
            else:
                invalid_is_observed += 1

    hard_failures: list[str] = []
    warnings: list[str] = []

    if row_count == 0:
        hard_failures.append("zero_rows")
    if malformed_row_width > 0:
        hard_failures.append(f"malformed_row_width:{malformed_row_width}")
    if missing_required_fields > 0:
        hard_failures.append(f"missing_required_fields:{missing_required_fields}")
    if invalid_required_numeric > 0:
        hard_failures.append(f"invalid_required_numeric:{invalid_required_numeric}")
    if invalid_is_observed > 0:
        hard_failures.append(f"invalid_is_observed:{invalid_is_observed}")
    if observed_missing_or_nonfinite_pos > 0:
        hard_failures.append(f"observed_missing_or_nonfinite_pos:{observed_missing_or_nonfinite_pos}")
    if unobserved_has_position > 0:
        hard_failures.append(f"unobserved_has_position:{unobserved_has_position}")
    if non_finite_optional_kinematics > 0:
        hard_failures.append(f"non_finite_optional_kinematics:{non_finite_optional_kinematics}")
    if negative_speed_rows > 0:
        hard_failures.append(f"negative_speed_rows:{negative_speed_rows}")
    if non_finite_z_native > 0:
        hard_failures.append(f"non_finite_z_native:{non_finite_z_native}")
    if hard_out_of_bounds_50m > 0:
        hard_failures.append(f"hard_out_of_bounds_50m:{hard_out_of_bounds_50m}")
    if non_monotonic_entity_frames > 0:
        hard_failures.append(f"non_monotonic_entity_frames:{non_monotonic_entity_frames}")
    if non_monotonic_entity_ts > 0:
        hard_failures.append(f"non_monotonic_entity_ts:{non_monotonic_entity_ts}")
    if invalid_entity_types > 0:
        hard_failures.append(f"invalid_entity_types:{invalid_entity_types}")
    if ball_with_team_id > 0:
        hard_failures.append(f"ball_with_team_id:{ball_with_team_id}")
    if len(periods_seen) != 1:
        hard_failures.append(f"multiple_or_zero_periods_in_file:{sorted(periods_seen)}")

    if schema_version == "v1.0_base_25col":
        warnings.append("legacy_v1_0_schema_without_optional_ball_attrs")
    if warn_out_of_bounds_5m > 0:
        warnings.append(f"out_of_bounds_beyond_5m:{warn_out_of_bounds_5m}")
    if extreme_player_speed_gt_14mps > 0:
        warnings.append(f"extreme_player_speed_gt_14mps:{extreme_player_speed_gt_14mps}")

    last_row = dict(zip(active_fields, last_row_raw)) if last_row_raw is not None else None
    passed = len(hard_failures) == 0

    return {
        "file": str(p),
        "schema_ok": True,
        "schema_version": schema_version,
        "passed": passed,
        "hard_failures": hard_failures,
        "warnings": warnings,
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
        "malformed_row_width": malformed_row_width,
        "missing_required_fields": missing_required_fields,
        "invalid_required_numeric": invalid_required_numeric,
        "invalid_is_observed": invalid_is_observed,
        "observed_missing_or_nonfinite_pos": observed_missing_or_nonfinite_pos,
        "unobserved_has_position": unobserved_has_position,
        "non_finite_optional_kinematics": non_finite_optional_kinematics,
        "negative_speed_rows": negative_speed_rows,
        "non_finite_z_native": non_finite_z_native,
        "hard_out_of_bounds_50m": hard_out_of_bounds_50m,
        "out_of_bounds_beyond_5m": warn_out_of_bounds_5m,
        "out_of_bounds_by_entity": dict(oob_by_entity.most_common(10)),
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


def validate_normalized_root(
    normalized_root: str | Path,
    out_json: str | Path | None = None,
    *,
    require_latest_schema: bool = False,
) -> dict[str, object]:
    """Validate all normalized tracking files across datasets and check cross-match ID uniqueness."""
    root = Path(normalized_root)
    files = sorted(root.glob("*/*/tracking_p*.csv*"))
    per_file = []
    entity_to_matches: dict[str, set[str]] = {}

    for f in files:
        rep = validate_tracking_file(f, require_latest_schema=require_latest_schema)
        match_key = f"{f.parents[1].name}/{f.parent.name}"
        for eid in rep.pop("entity_ids", []):
            entity_to_matches.setdefault(eid, set()).add(match_key)
        per_file.append(rep)
        print(
            f"[ValidateTracking] {match_key}/{f.name}: passed={rep['passed']} "
            f"schema={rep.get('schema_version')} rows={rep['row_count']:,} "
            f"hard_fail={rep['hard_failures']} warn={rep['warnings']}",
            flush=True,
        )

    collisions = {eid: sorted(ms) for eid, ms in entity_to_matches.items() if len(ms) > 1}
    summary = {
        "normalized_root": str(root),
        "files_checked": len(per_file),
        "all_files_passed": all(r["passed"] for r in per_file) and len(per_file) > 0 and len(collisions) == 0,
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
    p.add_argument("--require-latest-schema", action="store_true")
    a = p.parse_args()
    summary = validate_normalized_root(a.normalized_root, a.out, require_latest_schema=a.require_latest_schema)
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
