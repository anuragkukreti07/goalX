"""Inspect and stream-normalize all local Metrica Sports sample games."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loaders.common_schema import write_json
from loaders.metrica import (
    coordinate_system_info,
    inspect_game_metadata,
    inventory_metrica,
    normalize_game,
)


def run_metrica(raw_dir: str | Path, out_dir: str | Path, *, normalize: bool = True, match_filter: set[str] | None = None) -> dict[str, object]:
    games = inventory_metrica(raw_dir)
    if match_filter:
        games = [g for g in games if g.match_id in match_filter]

    reports = []
    for gf in games:
        t0 = time.perf_counter()
        if normalize:
            rep = normalize_game(gf, out_dir, compress=True)
            rep["elapsed_s"] = round(time.perf_counter() - t0, 2)
        else:
            rep = inspect_game_metadata(gf)
        reports.append(rep)
        print(
            f"[Metrica] {gf.match_id} ({gf.format_kind}): rows={rep.get('total_tracking_rows', 'n/a')} "
            f"events={rep.get('events', {}).get('events_written', 'n/a')} "
            f"elapsed={rep.get('elapsed_s', 0)}s",
            flush=True,
        )

    summary = {
        "dataset": "metrica",
        "raw_dir": str(raw_dir),
        "match_count": len(reports),
        "coordinate_system": coordinate_system_info(),
        "matches": reports,
    }
    if normalize:
        write_json(Path(out_dir) / "metrica" / "summary.json", summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect and normalize Metrica Sports sample games.")
    p.add_argument("--raw-dir", default="data/external/metrica-sample-data")
    p.add_argument("--out-dir", default="data/external/normalized")
    p.add_argument("--inspect-only", action="store_true")
    p.add_argument("--match-id", action="append", help="Optional filter for specific Metrica match IDs")
    a = p.parse_args()
    summary = run_metrica(
        a.raw_dir,
        a.out_dir,
        normalize=not a.inspect_only,
        match_filter=set(a.match_id) if a.match_id else None,
    )
    print(json.dumps({"match_count": summary["match_count"]}, indent=2))


if __name__ == "__main__":
    main()
