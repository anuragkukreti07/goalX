"""Inspect and stream-normalize all local DFL / IDSSE matches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loaders.common_schema import write_json
from loaders.dfl_idsse import (
    coordinate_system_info,
    inspect_match_metadata,
    inventory_dfl,
    normalize_match,
)


def run_dfl(raw_dir: str | Path, out_dir: str | Path, *, normalize: bool = True, match_filter: set[str] | None = None) -> dict[str, object]:
    matches = inventory_dfl(raw_dir)
    if match_filter:
        matches = [m for m in matches if m.match_id in match_filter]

    reports = []
    for mf in matches:
        t0 = time.perf_counter()
        if normalize:
            rep = normalize_match(mf, out_dir, compress=True)
            rep["elapsed_s"] = round(time.perf_counter() - t0, 2)
        else:
            meta = inspect_match_metadata(mf.matchinfo_path)
            rep = {
                "match_id": mf.match_id,
                "competition_name": meta["competition_name"],
                "match_title": meta["match_title"],
                "pitch_length_m": meta["pitch_length_m"],
                "pitch_width_m": meta["pitch_width_m"],
                "has_events": mf.events_path is not None,
                "has_positions": mf.positions_path is not None,
            }
        reports.append(rep)
        print(
            f"[DFL] {mf.match_id}: rows={rep.get('total_tracking_rows', 'n/a')} "
            f"events={rep.get('events', {}).get('events_written', 'n/a')} "
            f"elapsed={rep.get('elapsed_s', 0)}s",
            flush=True,
        )

    summary = {
        "dataset": "dfl_idsse",
        "raw_dir": str(raw_dir),
        "match_count": len(reports),
        "coordinate_system": coordinate_system_info(),
        "matches": reports,
    }
    if normalize:
        write_json(Path(out_dir) / "dfl_idsse" / "summary.json", summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect and normalize DFL/IDSSE dataset.")
    p.add_argument("--raw-dir", default="data/external/dfl-idsse")
    p.add_argument("--out-dir", default="data/external/normalized")
    p.add_argument("--inspect-only", action="store_true")
    p.add_argument("--match-id", action="append", help="Optional filter for specific DFL match IDs")
    a = p.parse_args()
    summary = run_dfl(
        a.raw_dir,
        a.out_dir,
        normalize=not a.inspect_only,
        match_filter=set(a.match_id) if a.match_id else None,
    )
    print(json.dumps({"match_count": summary["match_count"]}, indent=2))


if __name__ == "__main__":
    main()
