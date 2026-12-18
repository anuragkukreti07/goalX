"""Create labelled mathematical fixtures for Windows pipeline integration tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


HOMOGRAPHY = np.array([[1.5, 0, 0], [0, 1.8, 0], [0, 0, 1]], dtype=float)


def create_fixture(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    frames = root / "frames"
    frames.mkdir(exist_ok=True)
    pitch = root / "synthetic_pitch.png"
    detections_path = root / "synthetic_detections.csv"
    rows: list[dict[str, float | int | str]] = []
    truth: list[dict[str, float | int | str]] = []

    # Ten fixed players in two synthetic jersey colours. Small deterministic
    # motion keeps ByteTrack stable while the ball cycles among same-team IDs.
    player_x = [110, 165, 220, 275, 330, 390, 445, 500, 555, 610]
    player_y = [65, 115, 165, 215, 265, 65, 115, 165, 215, 265]
    for frame_id in range(1, 51):
        image = np.full((360, 700, 3), (45, 130, 45), dtype=np.uint8)
        for index, (base_x, base_y) in enumerate(zip(player_x, player_y)):
            x = base_x + (frame_id % 3)
            y = base_y
            team = "home" if index < 5 else "away"
            colour = (220, 40, 30) if team == "home" else (30, 40, 220)
            box = (x - 16, y - 58, x + 16, y + 2)
            cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), colour, -1)
            rows.append({"frame_id": frame_id, "object_type": "player", "track_id": -1,
                         "fixture_object_id": f"player_{index + 1:02d}",
                         "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "conf": 0.99})
            foot = np.array([[[x, y + 2]]], dtype=np.float32)
            px, py = cv2.perspectiveTransform(foot, HOMOGRAPHY).reshape(2)
            truth.append({"frame_id": frame_id, "fixture_object_id": f"player_{index + 1:02d}",
                          "team": team, "image_x": x, "image_y": y + 2,
                          "pitch_x": round(float(px), 3), "pitch_y": round(float(py), 3)})

        owner = ((frame_id - 1) // 10) % 5
        bx = player_x[owner] + (frame_id % 3)
        by = player_y[owner] - 4
        rows.append({"frame_id": frame_id, "object_type": "ball", "track_id": -1,
                     "fixture_object_id": "ball", "x1": bx - 4, "y1": by - 4,
                     "x2": bx + 4, "y2": by + 4, "conf": 0.99})
        ball_point = np.array([[[bx, by + 4]]], dtype=np.float32)
        px, py = cv2.perspectiveTransform(ball_point, HOMOGRAPHY).reshape(2)
        truth.append({"frame_id": frame_id, "fixture_object_id": "ball", "team": "unassigned",
                      "image_x": bx, "image_y": by + 4,
                      "pitch_x": round(float(px), 3), "pitch_y": round(float(py), 3)})
        if not cv2.imwrite(str(frames / f"{frame_id:06d}.jpg"), image):
            raise OSError(f"Failed to write synthetic frame {frame_id}")

    pd.DataFrame(rows).to_csv(detections_path, index=False)
    pd.DataFrame([{"fixture_object_id": f"player_{index + 1:02d}",
                   "team": "home" if index < 5 else "away"}
                  for index in range(10)]).to_csv(root / "synthetic_team_assignments.csv", index=False)
    pd.DataFrame(truth).to_csv(root / "synthetic_ground_truth_coordinates.csv", index=False)

    field = np.full((680, 1050, 3), (36, 105, 36), dtype=np.uint8)
    cv2.rectangle(field, (20, 20), (1030, 660), (235, 235, 235), 3)
    cv2.line(field, (525, 20), (525, 660), (235, 235, 235), 2)
    cv2.circle(field, (525, 340), 70, (235, 235, 235), 2)
    if not cv2.imwrite(str(pitch), field):
        raise OSError(f"Failed to write synthetic pitch: {pitch}")
    np.savez_compressed(root / "synthetic_homography.npz", homography=HOMOGRAPHY)
    (root / "SYNTHETIC_FIXTURE.json").write_text(json.dumps({
        "label": "SYNTHETIC SOFTWARE INTEGRATION FIXTURE",
        "not_match_footage": True,
        "not_model_predictions": True,
        "not_accuracy_evidence": True,
        "contents": ["12 numbered generated images", "deterministic player and ball boxes",
                     "synthetic team assignments", "ground-plane coordinates calculated from known homography",
                     "generated pitch background"],
    }, indent=2), encoding="utf-8")
    (root / "README.txt").write_text(
        "SYNTHETIC SOFTWARE INTEGRATION FIXTURE.\n"
        "These generated images, boxes, team labels, and coordinates are mathematical test data.\n"
        "They are not match footage, genuine model predictions, or accuracy evidence.\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, help="Fixture destination directory")
    args = parser.parse_args()
    create_fixture(Path(args.out_dir))
    print(f"Created labelled synthetic software fixture at: {args.out_dir}")


if __name__ == "__main__":
    main()
