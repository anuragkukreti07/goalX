"""CLI contracts and deterministic synthetic pipeline integration checks."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "scripts" / "run_pipeline.ps1"


def _run(module: str, *args: object) -> None:
    result = subprocess.run(
        [sys.executable, "-m", module, *(str(arg) for arg in args)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    assert result.returncode == 0, (
        f"{module} failed ({result.returncode})\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_powershell_python_cli_contracts_and_help():
    script = PIPELINE.read_text(encoding="utf-8")
    invocations = re.findall(r"& \$Python -m (goalx\.[\w.]+)([^\r\n]*)", script)
    assert invocations
    for module, args in invocations:
        help_result = subprocess.run(
            [sys.executable, "-m", module, "--help"], cwd=ROOT,
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        assert help_result.returncode == 0, f"{module} --help: {help_result.stderr}"
        assert "usage:" in help_result.stdout.lower()
        accepted = set(re.findall(r"--[a-z0-9][a-z0-9-]*", help_result.stdout.lower()))
        requested = set(re.findall(r"--[a-z0-9][a-z0-9-]*", args.lower()))
        assert requested <= accepted, f"{module}: orchestrator flags {requested - accepted} not in {accepted}"

    for module in (
        "goalx.ps2_ml.tactical_radar", "goalx.ps2_ml.clutch_score",
        "goalx.ps2_ml.pitch_control", "goalx.ps2_ml.team_classifier",
        "goalx.ps2_ml.formation_detector", "goalx.ps4_research.player_rating",
        "goalx.ps3_ml.ball_trajectory", "goalx.ps3_ml.export_report",
        "goalx.ps2_ml.broadcast_overlay", "goalx.velocity_heatmap",
    ):
        assert re.search(rf"-m {re.escape(module)}\b", script), f"missing orchestrator stage: {module}"


def _synthetic_fixture(root: Path) -> tuple[Path, Path, Path]:
    """Generate mathematical test data, never match footage or model output."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "create_synthetic_fixture.py"), "--out-dir", str(root)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (root / "synthetic_team_assignments.csv").is_file()
    assert (root / "synthetic_ground_truth_coordinates.csv").is_file()
    return root / "frames", root / "synthetic_pitch.png", root / "synthetic_homography.npz"


def test_synthetic_downstream_pipeline_outputs(tmp_path: Path):
    frames, pitch, homography = _synthetic_fixture(tmp_path)
    output = tmp_path / "outputs"
    output.mkdir()
    detections = tmp_path / "synthetic_detections.csv"

    stages = [
        ("goalx.ps1_cv.track_players", ["--detections", detections, "--out", output / "tracked.csv",
                                         "--sample-img", frames / "000001.jpg"]),
    ]
    for module, args in stages:
        _run(module, *args)
    tracked = output / "tracked.csv"
    assert tracked.is_file()

    _run("goalx.ps1_cv.project_tracks", "--tracks", tracked, "--homography", homography,
         "--pitch", pitch, "--out-dir", output / "projected")
    projected = output / "projected" / "projected_tracks.csv"
    assert projected.is_file()
    _run("goalx.ps1_cv.smooth_tracks", "--tracks", projected, "--out", output / "smoothed.csv")
    smoothed = output / "smoothed.csv"
    assert smoothed.is_file()
    _run("goalx.ps1_cv.spatial_analytics", "--tracks", smoothed, "--out", output / "spatial_analytics.csv")
    assert (output / "spatial_analytics.csv").is_file()
    _run("goalx.ps1_cv.extract_events", "--tracks", smoothed, "--out", output / "events.csv")
    events = output / "events.csv"
    assert events.is_file()

    teams = output / "team_labels.csv"
    _run("goalx.ps2_ml.team_classifier", "--tracks", tracked, "--frames-dir", frames,
         "--projected-tracks", projected, "--out", teams, "--samples", "12", "--min-anchor", "2")
    assert teams.is_file()
    formations = output / "formations.csv"
    _run("goalx.ps2_ml.formation_detector", "--tracks", smoothed, "--teams", teams, "--out", formations)
    assert formations.is_file()

    control_dir = output / "pitch_control"
    _run("goalx.ps2_ml.pitch_control", "--tracks", smoothed, "--teams", teams,
         "--pitch", pitch, "--out-dir", control_dir, "--heatmap")
    control = control_dir / "pitch_control.csv"
    assert control.is_file() and (control_dir / "control_heatmap.csv").is_file()
    clutch = output / "clutch_scores.csv"
    _run("goalx.ps2_ml.clutch_score", "--events", events, "--tracks", smoothed,
         "--pitch-control", control, "--teams", teams, "--out", clutch)
    assert clutch.is_file()
    radar_dir = output / "radar"
    _run("goalx.ps2_ml.tactical_radar", "--tracks", smoothed, "--teams", teams,
         "--control", control, "--clutch", clutch, "--out-dir", radar_dir)
    assert (radar_dir / "player_stats.csv").is_file()
    assert (radar_dir / "radar_team_comparison.png").is_file()

    ball_dir = output / "ball_trajectory"
    _run("goalx.ps3_ml.ball_trajectory", "--ball", smoothed, "--out-dir", ball_dir)
    ball = ball_dir / "interpolated_ball.csv"
    assert ball.is_file()
    pass_dir = output / "pass_network"
    _run("goalx.ps3_ml.pass_network", "--events", events, "--tracks", smoothed,
         "--teams", teams, "--ball", ball, "--pitch", pitch, "--out-dir", pass_dir)
    assert (pass_dir / "pass_network.csv").is_file()
    assert not pd.read_csv(pass_dir / "pass_network.csv").empty, "synthetic ball path should produce valid same-team pass transitions"
    actions_dir = output / "actions"
    _run("goalx.ps3_ml.action_classifier", "--tracks", smoothed, "--teams", teams,
         "--ball", ball, "--events", events, "--out-dir", actions_dir)
    assert (actions_dir / "actions.csv").is_file()
    ratings_dir = output / "player_ratings"
    _run("goalx.ps4_research.player_rating", "--tracks", smoothed, "--teams", teams,
         "--clutch", clutch, "--centrality", pass_dir / "centrality_all.csv",
         "--events", events, "--actions", actions_dir / "actions.csv",
         "--analytics", output / "spatial_analytics.csv", "--control", control,
         "--out-dir", ratings_dir)
    ratings_csv = ratings_dir / "player_ratings.csv"
    assert ratings_csv.is_file()
    ratings = pd.read_csv(ratings_csv)
    assert ratings["clutch_n"].isna().all(), "missing clutch data must remain unavailable, not score zero"

    heatmaps = output / "heatmaps"
    _run("goalx.velocity_heatmap", "--tracks", smoothed, "--teams", teams,
         "--pitch", pitch, "--out-dir", heatmaps)
    assert (heatmaps / "heatmap_all_speed.png").is_file()
    report = output / "SYNTHETIC_match_report.html"
    _run("goalx.ps3_ml.export_report", "--tracks", smoothed, "--events", events,
         "--clutch", clutch, "--pass-net-dir", pass_dir, "--actions", actions_dir / "actions.csv",
         "--radar-dir", radar_dir, "--heatmaps-dir", heatmaps, "--formation", formations,
         "--out", report, "--title", "SYNTHETIC INTEGRATION FIXTURE - NOT MATCH ANALYTICS")
    html = report.read_text(encoding="utf-8")
    assert "SYNTHETIC INTEGRATION FIXTURE" in html
    assert "Unavailable: no xG prediction data was supplied" in html
    assert "Formation timeline" in html


def test_full_synthetic_powershell_orchestrator(tmp_path: Path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        import pytest
        pytest.skip("PowerShell is required to execute the Windows orchestration script")
    frames, pitch, homography = _synthetic_fixture(tmp_path)
    output = tmp_path / "SYNTHETIC_pipeline_outputs"
    output.mkdir()
    shutil.copy2(tmp_path / "synthetic_detections.csv", output / "detections.csv")
    command = [
        shell, "-NoProfile", "-File", str(PIPELINE),
        "-FramesDir", str(frames), "-Homography", str(homography), "-Pitch", str(pitch),
        "-OutputDir", str(output), "-SkipDetection",
        "-ReportTitle", "SYNTHETIC INTEGRATION FIXTURE - NOT MATCH ANALYTICS",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", check=False)
    assert result.returncode == 0, f"PowerShell pipeline failed\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    expected = [
        "tracked.csv", "projected/projected_tracks.csv", "smoothed.csv",
        "spatial_analytics.csv", "events.csv", "team_labels.csv", "formations.csv",
        "pitch_control/pitch_control.csv", "pitch_control/control_heatmap.csv",
        "clutch_scores.csv", "radar/player_stats.csv", "ball_trajectory/interpolated_ball.csv",
        "pass_network/pass_network.csv", "actions/actions.csv", "offside/offside_events.csv",
        "momentum/momentum_timeline.csv", "player_ratings/player_ratings.csv",
        "heatmaps/heatmap_all_speed.png", "tracking_visualisation.mp4",
        "broadcast_overlay.mp4", "match_report.html",
    ]
    for relative in expected:
        artifact = output / relative
        assert artifact.is_file() and artifact.stat().st_size > 0, f"missing or empty synthetic pipeline output: {relative}"
    assert "SYNTHETIC INTEGRATION FIXTURE" in (output / "match_report.html").read_text(encoding="utf-8")

