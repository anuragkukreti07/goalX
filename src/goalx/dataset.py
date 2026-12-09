"""Input checks for real SoccerNet-style frame sequences."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def validate_frame_sequence(frames_dir: str | Path, min_frames: int = 2) -> dict[str, object]:
    """Validate numbered JPEG frames without inventing or modifying samples."""
    directory = Path(frames_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Frame directory does not exist: {directory}")
    frames = sorted(directory.glob("*.jpg"))
    if len(frames) < min_frames:
        raise ValueError(f"Expected at least {min_frames} .jpg frames in {directory}; found {len(frames)}")

    frame_ids: list[int] = []
    for frame in frames:
        if not frame.stem.isdecimal():
            raise ValueError(f"Frame filename must have a numeric stem: {frame.name}")
        frame_ids.append(int(frame.stem))
        if frame.stat().st_size == 0:
            raise ValueError(f"Frame file is empty: {frame}")
    if len(set(frame_ids)) != len(frame_ids):
        raise ValueError("Frame filenames contain duplicate numeric IDs")

    sample_paths = [frames[0]] if len(frames) == 1 else [frames[0], frames[-1]]
    dimensions = set()
    for path in sample_paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"OpenCV cannot decode frame: {path}")
        dimensions.add((int(image.shape[1]), int(image.shape[0])))
    if len(dimensions) != 1:
        raise ValueError("First and last frame dimensions differ")
    width, height = dimensions.pop()
    return {
        "frames_dir": str(directory.resolve()),
        "frame_count": len(frames),
        "first_frame": str(frames[0].resolve()),
        "last_frame": str(frames[-1].resolve()),
        "width": width,
        "height": height,
        "first_frame_id": min(frame_ids),
        "last_frame_id": max(frame_ids),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate an existing numbered JPEG frame sequence.")
    parser.add_argument("frames_dir", type=Path)
    args = parser.parse_args()
    result = validate_frame_sequence(args.frames_dir)
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
