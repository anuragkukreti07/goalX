from pathlib import Path
import importlib
import inspect
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

from goalx.ps1_cv.project_tracks import _project_all, TrackProjector
from goalx.ps1_cv import detect_ball
from goalx.ps1_cv.smooth_tracks import smooth_tracks
from goalx.ps1_cv.track_players import run_tracking, TRACK_COLUMNS
from goalx.ps1_cv.bytetrack.matching import ious
from goalx.ps1_cv.extract_events import run as extract_events, EVENT_COLUMNS
from goalx.run_goalx import _build_pipeline
from goalx.dataset import validate_frame_sequence


def test_all_goalx_modules_import():
    root = Path(__file__).resolve().parents[1] / "src" / "goalx"
    modules = ["goalx." + ".".join(path.relative_to(root).with_suffix("").parts)
               for path in root.rglob("*.py") if path.name != "__init__.py"]
    for module in modules:
        importlib.import_module(module)


def test_pipeline_clis_show_help():
    modules = [
        "goalx.ps1_cv.detect_ball", "goalx.ps1_cv.track_players",
        "goalx.ps1_cv.project_tracks", "goalx.ps1_cv.smooth_tracks",
        "goalx.ps1_cv.spatial_analytics", "goalx.ps1_cv.extract_events",
        "goalx.ps2_ml.team_classifier", "goalx.ps2_ml.formation_detector",
        "goalx.ps2_ml.pitch_control", "goalx.ps2_ml.clutch_score",
        "goalx.ps2_ml.tactical_radar", "goalx.ps2_ml.broadcast_overlay",
        "goalx.ps3_ml.train_xg", "goalx.ps3_ml.ball_trajectory",
        "goalx.ps3_ml.pass_network", "goalx.ps3_ml.action_classifier",
        "goalx.ps3_ml.export_report", "goalx.ps4_research.offside_detector",
        "goalx.ps4_research.momentum_score", "goalx.ps4_research.player_rating",
        "goalx.ps4_research.temporal_xg", "goalx.ps4_research.fine_tune_yolo",
    ]
    for module in modules:
        result = subprocess.run([sys.executable, "-m", module, "--help"],
                                capture_output=True, text=True, check=False)
        assert result.returncode == 0, f"{module}: {result.stderr}"
        assert "usage:" in result.stdout.lower()


def test_coco_model_ball_detection_defaults_to_sports_ball_class():
    assert inspect.signature(detect_ball.run).parameters["ball_class"].default == 32
    # Deterministic box rows exercise duplicate/noise filtering only; they are
    # not observations from a match.
    kept = detect_ball._keep_best_ball([
        {"frame_id": 1, "object_type": "ball", "track_id": -1,
         "x1": 10, "y1": 10, "x2": 20, "y2": 20, "conf": 0.4},
        {"frame_id": 1, "object_type": "ball", "track_id": -1,
         "x1": 11, "y1": 11, "x2": 21, "y2": 21, "conf": 0.8},
        {"frame_id": 2, "object_type": "ball", "track_id": -1,
         "x1": 10, "y1": 10, "x2": 12, "y2": 12, "conf": 0.9},
    ])
    assert len(kept) == 1 and kept[0]["frame_id"] == 1 and kept[0]["conf"] == 0.8


def test_configured_orchestrator_references_only_existing_scripts():
    import yaml
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config" / "goalx_config.yaml").read_text(encoding="utf-8"))
    stages = _build_pipeline(config)
    assert stages
    assert all((root / stage.script).is_file() for stage in stages)
    assert stages[0].script.endswith("detect_ball.py")
    assert not any("train" in stage.script.lower() or "fine_tune" in stage.script.lower() for stage in stages)


def test_frame_sequence_prerequisite_accepts_gaps_and_rejects_bad_inputs(tmp_path: Path):
    # These generated JPEGs are validation fixtures only, not football samples.
    frames = tmp_path / "img1"
    frames.mkdir()
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    cv2.imwrite(str(frames / "000001.jpg"), image)
    cv2.imwrite(str(frames / "000003.jpg"), image)
    report = validate_frame_sequence(frames)
    assert report["frame_count"] == 2
    assert report["width"] == 32 and report["height"] == 24
    assert report["last_frame_id"] == 3  # missing frame 2 is not silently fabricated

    with pytest.raises(FileNotFoundError):
        validate_frame_sequence(tmp_path / "missing")
    (frames / "note.jpg").write_bytes(b"not a JPEG")
    with pytest.raises(ValueError, match="numeric stem"):
        validate_frame_sequence(frames)
    (frames / "note.jpg").unlink()
    (frames / "000005.jpg").write_bytes(b"not a JPEG")
    with pytest.raises(ValueError, match="cannot decode"):
        validate_frame_sequence(frames)


def test_homography_estimation_inverse_and_npz_roundtrip(tmp_path: Path):
    source = np.array([[100, 100], [500, 100], [500, 400], [100, 400],
                       [300, 250], [200, 350], [400, 150]], dtype=np.float32)
    expected = np.array([[1.8, 0.1, 35], [-0.05, 1.6, 22],
                         [0.0002, -0.0001, 1]], dtype=np.float64)
    target = cv2.perspectiveTransform(source.reshape(-1, 1, 2), expected).reshape(-1, 2)
    noisy = target.copy()
    noisy[4:] += np.array([[0.15, -0.1], [-0.1, 0.1], [0.05, 0.1]])
    noisy[-1] += np.array([120, -90])  # deterministic RANSAC outlier

    estimated, inliers = cv2.findHomography(source, noisy, cv2.RANSAC, 2.0)
    assert estimated is not None
    assert inliers is not None and int(inliers.sum()) >= 6
    projected = cv2.perspectiveTransform(source[:6].reshape(-1, 1, 2), estimated).reshape(-1, 2)
    assert np.mean(np.linalg.norm(projected - target[:6], axis=1)) < 1.0

    roundtrip = cv2.perspectiveTransform(
        projected.reshape(-1, 1, 2), np.linalg.inv(estimated)
    ).reshape(-1, 2)
    assert np.mean(np.linalg.norm(roundtrip - source[:6], axis=1)) < 1.0

    path = tmp_path / "calibration" / "homography.npz"
    path.parent.mkdir(parents=True)
    np.savez_compressed(path, homography=estimated)
    projector = TrackProjector(tmp_path / "tracks.csv", path,
                               tmp_path / "pitch.png", tmp_path / "output")
    projector._load_homography()
    restored = projector.H
    assert np.allclose(restored, estimated)


def test_projection_uses_bbox_foot_point_and_marks_out_of_canvas():
    H = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    detections = pd.DataFrame([
        {"frame_id": 1, "track_id": 7, "x1": 95, "y1": 70, "x2": 105, "y2": 100},
        {"frame_id": 1, "track_id": 8, "x1": 400, "y1": 70, "x2": 420, "y2": 100},
    ])
    projected = _project_all(detections, H, pitch_w=200, pitch_h=150)
    assert projected.loc[projected.track_id == 7, "img_x"].item() == 100
    assert projected.loc[projected.track_id == 7, "img_y"].item() == 100
    assert bool(projected.loc[projected.track_id == 7, "in_canvas"].item())
    assert not bool(projected.loc[projected.track_id == 8, "in_canvas"].item())
    assert projected.loc[projected.track_id == 8, "pitch_x"].item() == 200


def test_smoothing_separates_missing_frame_gaps_and_preserves_ball_nans():
    tracks = pd.DataFrame([
        {"frame_id": 1, "track_id": 1, "pitch_x": 10.0, "pitch_y": 10.0},
        {"frame_id": 2, "track_id": 1, "pitch_x": 20.0, "pitch_y": 20.0},
        {"frame_id": 20, "track_id": 1, "pitch_x": 100.0, "pitch_y": 100.0},
        {"frame_id": 1, "track_id": -1, "pitch_x": 30.0, "pitch_y": 30.0},
        {"frame_id": 2, "track_id": -1, "pitch_x": np.nan, "pitch_y": np.nan},
        {"frame_id": 3, "track_id": -1, "pitch_x": 35.0, "pitch_y": 36.0},
    ])
    result = smooth_tracks(tracks, window=2, max_gap=2, max_speed=1000)
    player = result[result.track_id == 1].sort_values("frame_id")
    assert np.allclose(player.smooth_x.to_numpy(), [10, 15, 100])
    ball = result[result.track_id == -1].sort_values("frame_id")
    assert np.isnan(ball.iloc[1].smooth_x)
    assert np.isnan(ball.iloc[1].smooth_y)


def test_empty_detection_is_not_confused_with_valid_projection():
    empty = pd.DataFrame(columns=["frame_id", "track_id", "x1", "y1", "x2", "y2"])
    projected = _project_all(empty, np.eye(3), pitch_w=1050, pitch_h=680)
    assert projected.empty


def test_empty_detection_and_event_csv_keep_stable_headers(tmp_path: Path):
    # Tiny blank image is a filesystem/decoder fixture, not match footage.
    sample = tmp_path / "000001.jpg"
    cv2.imwrite(str(sample), np.zeros((32, 48, 3), dtype=np.uint8))
    detections = tmp_path / "empty_detections.csv"
    pd.DataFrame(columns=["frame_id", "object_type", "track_id", "x1", "y1", "x2", "y2", "conf"]).to_csv(detections, index=False)
    tracked_path = tmp_path / "tracked.csv"
    run_tracking(str(detections), str(tracked_path), str(sample))
    assert list(pd.read_csv(tracked_path).columns) == TRACK_COLUMNS

    smooth_path = tmp_path / "smooth.csv"
    pd.DataFrame([{"frame_id": 1, "track_id": 9, "smooth_x": 10, "smooth_y": 12}]).to_csv(smooth_path, index=False)
    events_path = tmp_path / "events.csv"
    extract_events(str(smooth_path), str(events_path))
    assert list(pd.read_csv(events_path).columns) == EVENT_COLUMNS


def test_numpy_iou_and_bytetrack_association_on_explicit_fixture(tmp_path: Path):
    # Box coordinates below are mathematical unit-test fixtures, not footage.
    overlaps = ious([[0, 0, 10, 10], [20, 20, 30, 30]],
                    [[5, 5, 15, 15], [20, 20, 30, 30]])
    assert np.allclose(overlaps, [[1 / 7, 0], [0, 1]])

    image_path = tmp_path / "000001.jpg"
    cv2.imwrite(str(image_path), np.zeros((64, 96, 3), dtype=np.uint8))
    detections_path = tmp_path / "detections.csv"
    pd.DataFrame([
        {"frame_id": 1, "object_type": "player", "track_id": -1,
         "x1": 20, "y1": 10, "x2": 40, "y2": 60, "conf": 0.9},
        {"frame_id": 2, "object_type": "player", "track_id": -1,
         "x1": 21, "y1": 10, "x2": 41, "y2": 60, "conf": 0.9},
    ]).to_csv(detections_path, index=False)
    output_path = tmp_path / "tracked.csv"
    tracked = run_tracking(str(detections_path), str(output_path), str(image_path))
    ids = tracked[tracked.class_id == 0].track_id.unique()
    assert len(ids) == 1
    assert len(tracked[tracked.class_id == 0]) == 2

