import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loaders.coordinates import soccertrack_to_goalx, goalx_to_soccertrack
from baselines.reconstruct import constant_velocity, last_observed, kalman_constant_velocity, role_prior
from visibility.mask import inside_viewport, mask_observations
from evaluation.metrics import displacement_metrics
from visibility.run_occlusion import evaluate
from evaluation.annotation_dropout import run as run_annotation_dropout
from calibration.homography_eval import evaluate as evaluate_homography


def test_coordinate_roundtrip_explicit_axis_directions():
    x, y = soccertrack_to_goalx(0, 0, x_toward_right=True, y_toward_near_touchline=True)
    assert (float(x), float(y)) == (52.5, 34.0)
    rx, ry = soccertrack_to_goalx(1, 1, x_toward_right=True, y_toward_near_touchline=True)
    assert (float(rx), float(ry)) == (53.5, 35.0)
    a, b = goalx_to_soccertrack(x, y, x_toward_right=True, y_toward_near_touchline=True)
    assert (float(a), float(b)) == (0., 0.)
    with pytest.raises(ValueError):
        soccertrack_to_goalx(0, 0, x_toward_right=None, y_toward_near_touchline=True)


def test_predictors_use_only_pre_target_observations():
    track = [
        {"frame_id": 0, "pitch_x_m": 10., "pitch_y_m": 20.},
        {"frame_id": 10, "pitch_x_m": 12., "pitch_y_m": 20.},
        {"frame_id": 20, "pitch_x_m": 999., "pitch_y_m": 999.},
    ]
    assert last_observed(track, 20, 10) == (12., 20.)
    assert constant_velocity(track, 20, 10) == (14., 20.)
    pred = kalman_constant_velocity(track, 20, 10)
    assert pred[0] > 12 and pred[1] == pytest.approx(20)


def test_role_prior_uses_visible_peers_but_never_hidden_target_or_future():
    history=[{"player_id":"p1","frame_id":0,"pitch_x_m":0.,"pitch_y_m":10.,"role":"player"},
             {"player_id":"p1","frame_id":1,"pitch_x_m":1.,"pitch_y_m":10.,"role":"player"}]
    population=[{"player_id":"p1","frame_id":2,"pitch_x_m":999.,"pitch_y_m":99.,"role":"player"},
                {"player_id":"p2","frame_id":2,"pitch_x_m":20.,"pitch_y_m":10.,"role":"player"},
                {"player_id":"p3","frame_id":3,"pitch_x_m":1000.,"pitch_y_m":99.,"role":"player"}]
    pred=role_prior(history,2,1,population)
    assert pred[0] == pytest.approx(2.72)


def test_visibility_mask_does_not_mutate_ground_truth():
    rows = [{"pitch_x_m": 50., "pitch_y_m": 34., "player_id": 1},
            {"pitch_x_m": 5., "pitch_y_m": 4., "player_id": 2}]
    visible = mask_observations(rows, {"center_x_m": 50., "center_y_m": 34., "width_m": 20., "height_m": 20.})
    assert [r["player_id"] for r in visible] == [1]
    assert len(rows) == 2
    assert inside_viewport(50, 34, center_x_m=50, center_y_m=34, width_m=20, height_m=20)


def test_displacement_and_final_error_metrics():
    rows = [
        {"pred_x": 0., "pred_y": 0., "true_x": 3., "true_y": 4., "interval_id": "a"},
        {"pred_x": 0., "pred_y": 0., "true_x": 0., "true_y": 2., "interval_id": "a"},
    ]
    out = displacement_metrics(rows)
    assert out["count"] == 2
    assert out["mean_displacement_m"] == pytest.approx(3.5)
    assert out["final_displacement_m"] == pytest.approx(2.)


def test_occlusion_runner_keeps_hidden_rows_out_of_observations():
    rows=[]
    for f in range(5):
        rows.append({"player_id":"p1","frame_id":f,"pitch_x_m":10.+f,"pitch_y_m":20.,"role":"player"})
    cfg={"dataset":"fixture","dataset_version":"1","match_id":"m","sequence":"s",
         "annotation_source":"test fixture","fps":2,"condition":"fixed",
         "durations_s":[.5],"camera_path":[{"time_s":0,"center_x_m":10,"center_y_m":20,"width_m":6,"height_m":10}]}
    out=evaluate(rows,cfg)
    assert out["simulated_visibility_only"] is True
    assert out["metrics"]["last_observed"]["overall"]["count"] == 1


def test_real_annotation_dropout_is_not_labeled_as_offscreen():
    rows=[{"player_id":"p1","frame_id":i,"pitch_x_m":i*.1,"pitch_y_m":10.,"role":"player"}
          for i in range(8)]
    out=run_annotation_dropout(rows,dataset="fixture",version="1",sequence="s",fps=2,
                               annotation_source="fixture",durations=(.5,),sampling_rate=2)
    assert out["is_genuine_offscreen_evaluation"] is False
    assert out["observation_condition"].startswith("artificial per-identity")
    assert out["metrics"]["constant_velocity"]["overall"]["count"] > 0


def test_homography_harness_reports_metric_projection_error():
    rows=[]
    for i in range(10):
        x=float(i%5)*100.;y=float(i//5)*100.
        rows.append({"frame_id":i,"image_xy":[x,y],"pitch_xy_m":[x/10+2.,y/10+3.]})
    result=evaluate_homography(rows)
    assert result["estimated_static"]["count"] == 2
    assert result["estimated_static"]["mean_m"] < 1e-8
