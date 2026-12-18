"""Download SoccerNet tracking data through the supported SoccerNet API."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

from SoccerNet.Downloader import SoccerNetDownloader


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="tracking", choices=("tracking", "tracking-2023"))
    parser.add_argument("--split", nargs="+", default=["test"], choices=("train", "valid", "test", "challenge"))
    parser.add_argument("--destination", type=Path, default=Path("data/raw_videos"))
    args = parser.parse_args()

    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(destination)
    print(f"Destination: {destination}")
    print(f"Free disk space: {usage.free / (1024**3):.1f} GiB")
    print(f"Requesting official SoccerNet task={args.task!r}, split={args.split!r}")
    print("The SoccerNet downloader uses its current Hugging Face migration by default.")

    downloader = SoccerNetDownloader(LocalDirectory=str(destination))
    try:
        downloader.downloadDataTask(task=args.task, split=args.split)
    except Exception as exc:
        print(f"SoccerNet download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("If the requested archive is gated, request access and accept the NDA on its official Hugging Face dataset page, then authenticate with `hf auth login`.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
