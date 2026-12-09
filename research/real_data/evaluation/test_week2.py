"""Deterministic tests for Week 2 projective camera simulator, visibility taxonomy, and B0–B4 baselines.

Enforces all 12 causality, geometry, FOV-complement, covariance, and reproducibility invariants.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.contract import CausalProvenance, PredictionRecord
from baselines.kinematic import (
    B1Config,
    B2Config,
    B3Config,
    B4Config,
    ou_discrete_matrices,
    run_b0_abstain,
    run_b1_last_observed,
    run_b2_windowed_damped_cv,
    run_b3_ou_kalman,
    run_b4_ou_kalman_fov_complement,
)
from evaluation.week2_metrics import (
    energy_score_from_samples,
    gaussian_hdr_coverage_and_area,
    gaussian_nll_2d,
    particle_kde_nll_and_hdr,
)
from visibility.camera import (
    ProjectiveCamera,
    apply_homography,
    points_in_polygon,
    polygon_area,
    polygon_is_trapezoidal_not_axis_rect,
    validate_homography,
)
from visibility.policies import DEFAULT_CAMERA_POLICIES, simulate_camera_trajectory
from visibility.visibility_sim import (
    DetectorDropoutConfig,
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
    VIS_UNKNOWN,
    VIS_VISIBLE_DETECTED,
    simulate_visibility_labels,
)


# ---- Geometry & degeneracy tests (Invariants 6, 7, 8) ----

def test_homography_forward_inverse_consistency_and_trapezoid_shape():
    cam = ProjectiveCamera(aim_x_m=52.5, aim_y_m=34.0, hfov_deg=42.0)
    H = cam.homography_pitch_to_img()
    H_inv = cam.homography_img_to_pitch()

    test_pts = np.array([[20.0, 10.0], [52.5, 34.0], [75.0, 55.0], [40.0, 60.0]])
    uv, w_fwd = apply_homography(H, test_pts)
    assert np.all(w_fwd > 0)
    pts_rt, _ = apply_homography(H_inv, uv)
    assert np.allclose(pts_rt, test_pts, atol=1e-8)

    unclipped = cam.visible_ground_polygon(clip_to_pitch=False)
    assert len(unclipped) == 4
    assert polygon_is_trapezoidal_not_axis_rect(unclipped) is True
    # Near touchline (larger y) must be narrower horizontally than far touchline (smaller y)
    top_pts = unclipped[np.argsort(unclipped[:, 1])[:2]]
    bot_pts = unclipped[np.argsort(unclipped[:, 1])[2:]]
    far_width = abs(float(top_pts[1, 0] - top_pts[0, 0]))
    near_width = abs(float(bot_pts[1, 0] - bot_pts[0, 0]))
    assert far_width > near_width + 5.0


def test_camera_polygons_valid_across_all_policies_and_pitch_aims():
    for policy in DEFAULT_CAMERA_POLICIES.values():
        for ax in (10.0, 52.5, 95.0):
            for ay in (12.0, 34.0, 56.0):
                for hfov in (policy.hfov_min_deg, policy.hfov_max_deg):
                    cam = ProjectiveCamera(aim_x_m=ax, aim_y_m=ay, hfov_deg=hfov)
                    poly = cam.visible_ground_polygon(clip_to_pitch=True)
                    assert len(poly) >= 3
                    assert polygon_area(poly) > 100.0
                    assert np.all(poly[:, 0] >= -1e-9) and np.all(poly[:, 0] <= 105.0 + 1e-9)
                    assert np.all(poly[:, 1] >= -1e-9) and np.all(poly[:, 1] <= 68.0 + 1e-9)


def test_degenerate_camera_and_homography_fail_explicitly():
    with pytest.raises(ValueError, match="Singular"):
        validate_homography(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        validate_homography(np.array([[1, 0, np.nan], [0, 1, 0], [0, 0, 1]]))
    with pytest.raises(ValueError, match="hfov_deg"):
        ProjectiveCamera(aim_x_m=52.5, aim_y_m=34.0, hfov_deg=170.0).homography_pitch_to_img()
    with pytest.raises(ValueError, match="cam_height_m"):
        ProjectiveCamera(aim_x_m=52.5, aim_y_m=34.0, hfov_deg=40.0, cam_height_m=0.1).homography_pitch_to_img()
    # Flat grazing angle intersecting above horizon must fail explicitly
    with pytest.raises(ValueError, match="horizon|Degenerate"):
        ProjectiveCamera(aim_x_m=52.5, aim_y_m=-500.0, hfov_deg=70.0, cam_height_m=2.0).visible_ground_polygon()


# ---- Causality & leakage tests (Invariants 1, 2, 3, 11, 12) ----

def _synthetic_ball_timeline(n: int = 40):
    fids = np.arange(n, dtype=np.int64)
    ts = fids * 0.2
    ball = np.column_stack([20.0 + 1.5 * ts, 34.0 + 8.0 * np.sin(0.4 * ts)])
    ball_obs = np.ones(n, dtype=bool)
    return fids, ts, ball, ball_obs


def test_camera_causality_changing_future_ball_does_not_alter_past():
    fids, ts, ball_a, bobs = _synthetic_ball_timeline(40)
    ball_b = ball_a.copy()
    ball_b[20:, 0] = 99.0
    ball_b[20:, 1] = 5.0
    policy = DEFAULT_CAMERA_POLICIES["medium_broadcast"]

    s_a = simulate_camera_trajectory(fids, ts, ball_a, bobs, policy, seed=77)
    s_b = simulate_camera_trajectory(fids, ts, ball_b, bobs, policy, seed=77)

    for k in range(20):
        assert s_a[k].aim_x_m == pytest.approx(s_b[k].aim_x_m)
        assert s_a[k].aim_y_m == pytest.approx(s_b[k].aim_y_m)
        assert s_a[k].hfov_deg == pytest.approx(s_b[k].hfov_deg)
        assert np.allclose(s_a[k].visible_polygon_pitch, s_b[k].visible_polygon_pitch)

    # Verify emit_indices produces bit-for-bit identical states to slicing the full 25 Hz run
    idx = np.arange(0, 40, 5, dtype=np.int64)
    s_sub = simulate_camera_trajectory(fids, ts, ball_a, bobs, policy, seed=77, emit_indices=idx)
    assert len(s_sub) == len(idx)
    for out_i, full_i in enumerate(idx):
        assert s_sub[out_i].frame_id == s_a[int(full_i)].frame_id
        assert s_sub[out_i].aim_x_m == s_a[int(full_i)].aim_x_m
        assert np.allclose(s_sub[out_i].visible_polygon_pitch, s_a[int(full_i)].visible_polygon_pitch)


def test_baselines_causality_and_no_hidden_gt_leakage_and_reproducibility():
    fids, ts, ball, bobs = _synthetic_ball_timeline(35)
    cam_states = simulate_camera_trajectory(fids, ts, ball, bobs, DEFAULT_CAMERA_POLICIES["tight_follow"], seed=11)

    # One player moving cleanly; starts visible, goes offscreen around t=10..24, re-enters at t=25
    gt_a = np.zeros((35, 1, 2), dtype=np.float64)
    gt_a[:, 0, 0] = 22.0 + 0.5 * ts
    gt_a[:, 0, 1] = 34.0
    # Force player far offscreen during steps 10..24
    gt_a[10:25, 0, 0] = 92.0
    gt_av = np.ones((35, 1), dtype=bool)

    cats_a, obs_a = simulate_visibility_labels(gt_a, gt_av, cam_states, dropout_cfg=DetectorDropoutConfig(miss_rate=0.0))

    # Mutate future observations after step 20 AND mutate all hidden GT positions during offscreen window
    obs_b = obs_a.copy()
    obs_b[21:, 0] = np.array([5.0, 5.0])
    gt_mutated = gt_a.copy()
    gt_mutated[10:25, 0] = np.array([9999.0, 9999.0])
    # Notice baselines receive ONLY `obs`, never `gt` or future events; test invariance up to step 20!
    runners = [
        ("B0", lambda o, c: run_b0_abstain(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=o[:, 0], visibility_categories=c[:, 0])),
        ("B1", lambda o, c: run_b1_last_observed(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=o[:, 0], visibility_categories=c[:, 0])),
        ("B2", lambda o, c: run_b2_windowed_damped_cv(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=o[:, 0], visibility_categories=c[:, 0])),
        ("B3", lambda o, c: run_b3_ou_kalman(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=o[:, 0], visibility_categories=c[:, 0])),
        ("B4", lambda o, c: run_b4_ou_kalman_fov_complement(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=o[:, 0], visibility_categories=c[:, 0], camera_states=cam_states, cfg=B4Config(seed=123))),
    ]

    for name, fn in runners:
        p_a = fn(obs_a, cats_a)
        p_b = fn(obs_b, cats_a)
        p_repeat = fn(obs_a, cats_a)  # reproducibility check (Invariant 12)
        for k in range(21):
            p_a[k].validate()
            assert p_a[k].abstained == p_b[k].abstained == p_repeat[k].abstained, f"{name} abstention mismatch at {k}"
            if not p_a[k].abstained:
                assert np.allclose(p_a[k].mean_xy, p_b[k].mean_xy), f"{name} future leakage at step {k}"
                assert np.allclose(p_a[k].cov_xy, p_b[k].cov_xy), f"{name} future cov leakage at step {k}"
                assert np.allclose(p_a[k].mean_xy, p_repeat[k].mean_xy), f"{name} non-deterministic at step {k}"
                if p_a[k].samples_xy is not None:
                    assert np.allclose(p_a[k].samples_xy, p_repeat[k].samples_xy)


# ---- FOV-complement & in-FOV detector-miss guard tests (Invariants 4 & 5) ----

def test_b4_respects_in_fov_detector_miss_and_enforces_camera_excluded_complement():
    fids = np.arange(12, dtype=np.int64)
    ts = fids * 0.2
    ball = np.tile(np.array([52.5, 34.0]), (12, 1))
    bobs = np.ones(12, dtype=bool)
    cam_states = simulate_camera_trajectory(
        fids, ts, ball, bobs,
        DEFAULT_CAMERA_POLICIES["medium_broadcast"].__class__(
            policy_id="static_test", description="test",
            hfov_min_deg=40.0, hfov_max_deg=40.0, hfov_default_deg=40.0,
            tau_pan_s=0.5, tau_zoom_s=1.0, dead_zone_m=1.0,
            aim_jitter_std_m=0.0, zoom_jitter_std_deg=0.0,
        ),
        seed=1,
    )
    # Player sits inside FOV at center (52.5, 34.0) for steps 0..4, then goes unobserved for steps 5..11
    obs = np.full((12, 2), np.nan, dtype=np.float64)
    obs[:5] = np.array([52.5, 34.0])

    # Case A: missing due to `in_fov_detector_miss` -> B4 MUST NOT force player outside V_t!
    cats_miss = np.array([VIS_VISIBLE_DETECTED] * 5 + [VIS_IN_FOV_DETECTOR_MISS] * 7, dtype=object)
    b3_miss = run_b3_ou_kalman(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats_miss)
    b4_miss = run_b4_ou_kalman_fov_complement(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats_miss, camera_states=cam_states)
    for k in range(5, 12):
        assert b4_miss[k].distribution_type == "gaussian"
        assert b4_miss[k].samples_xy is None
        assert np.allclose(b4_miss[k].mean_xy, b3_miss[k].mean_xy)
        assert bool(points_in_polygon(b4_miss[k].mean_xy, cam_states[k].visible_polygon_pitch)) is True

    # Case B: missing due to `camera_excluded_offscreen` -> ALL B4 samples MUST lie strictly in Pitch \ V_t!
    cats_off = np.array([VIS_VISIBLE_DETECTED] * 5 + [VIS_CAMERA_EXCLUDED] * 7, dtype=object)
    b4_off = run_b4_ou_kalman_fov_complement(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats_off, camera_states=cam_states)
    for k in range(5, 12):
        rec = b4_off[k]
        rec.validate()
        assert rec.distribution_type == "weighted_particles"
        assert rec.samples_xy is not None and len(rec.samples_xy) == 256
        in_fov = points_in_polygon(rec.samples_xy, cam_states[k].unclipped_polygon_pitch)
        assert float(np.mean(in_fov)) == 0.0, "Camera-excluded B4 samples violated FOV complement!"
        assert float(np.mean(points_in_polygon(rec.samples_xy, cam_states[k].visible_polygon_pitch))) == 0.0
        assert np.all(rec.samples_xy[:, 0] >= -2.0) and np.all(rec.samples_xy[:, 0] <= 107.0)
        assert np.all(rec.samples_xy[:, 1] >= -2.0) and np.all(rec.samples_xy[:, 1] <= 70.0)


def test_goalkeeper_slightly_behind_goal_line_inside_camera_is_visible():
    """Players slightly outside pitch lines (e.g., goalkeeper at x=-0.3m) inside the camera viewport remain visible."""
    fids = np.arange(3, dtype=np.int64)
    ts = fids * 0.2
    ball = np.tile(np.array([8.0, 34.0]), (3, 1))
    bobs = np.ones(3, dtype=bool)
    cam_states = simulate_camera_trajectory(fids, ts, ball, bobs, DEFAULT_CAMERA_POLICIES["medium_broadcast"], seed=5)
    gt_xy = np.tile(np.array([[[-0.3, 34.0]]]), (3, 1, 1))
    gt_av = np.ones((3, 1), dtype=bool)
    cats, obs = simulate_visibility_labels(gt_xy, gt_av, cam_states, dropout_cfg=DetectorDropoutConfig(miss_rate=0.0))
    assert all(c == VIS_VISIBLE_DETECTED for c in cats[:, 0])
    assert np.all(np.isfinite(obs))


# ---- Uncertainty monotonicity, covariance PSD, OU mean-reversion & B2 edge cases (Invariants 9, 10) ----

def test_uncertainty_never_shrinks_without_new_evidence_and_ou_reverts_velocity():
    fids = np.arange(30, dtype=np.int64)
    ts = fids * 0.2
    obs = np.full((30, 2), np.nan, dtype=np.float64)
    # Observed moving right at 5 m/s for first 1.0 s (steps 0..5), then unobserved for 4.8 s
    for k in range(6):
        obs[k] = np.array([20.0 + 5.0 * ts[k], 34.0])
    cats = np.array([VIS_VISIBLE_DETECTED] * 6 + [VIS_CAMERA_EXCLUDED] * 24, dtype=object)

    b1 = run_b1_last_observed(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats)
    b2 = run_b2_windowed_damped_cv(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats)
    b3 = run_b3_ou_kalman(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats, cfg=B3Config(theta=0.8, sigma_a=3.0, sigma_meas=0.25))

    for name, preds in (("B1", b1), ("B2", b2), ("B3", b3)):
        traces = []
        for k in range(6, 30):
            preds[k].validate()
            tr = float(np.trace(preds[k].cov_xy))
            traces.append(tr)
        for a, b in zip(traces, traces[1:]):
            assert b >= a - 1e-9, f"{name} uncertainty shrank without new evidence: {a} -> {b}"

    # Verify true OU mean-reversion: B3 implied step displacement shrinks toward 0 over long horizon
    d_early = float(np.linalg.norm(b3[7].mean_xy - b3[6].mean_xy))
    d_late = float(np.linalg.norm(b3[29].mean_xy - b3[28].mean_xy))
    assert d_late < 0.2 * d_early, "B3 OU-Kalman did not exhibit velocity mean reversion!"

    # Verify exact OU Q(dt) is symmetric positive definite across variable dt
    for dt in (0.04, 0.2, 1.0, 5.0):
        _, Q = ou_discrete_matrices(dt, theta=0.7, sigma_a=3.5)
        assert np.allclose(Q, Q.T)
        assert float(np.min(np.linalg.eigvalsh(Q))) > 0.0


def test_b2_handles_long_gap_and_abrupt_direction_change():
    # Variable dt with a 4-second gap followed by abrupt reversal
    ts = np.array([0.0, 0.2, 0.4, 4.4, 4.6, 4.8, 5.0, 5.2], dtype=np.float64)
    fids = np.arange(len(ts), dtype=np.int64)
    obs = np.array(
        [
            [20.0, 34.0],
            [21.0, 34.0],
            [22.0, 34.0],
            [40.0, 34.0],  # after 4s gap, now reversing left!
            [39.0, 34.0],
            [38.0, 34.0],
            [np.nan, np.nan],
            [np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    cats = np.array([VIS_VISIBLE_DETECTED] * 6 + [VIS_CAMERA_EXCLUDED] * 2, dtype=object)
    preds = run_b2_windowed_damped_cv(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats)
    # After reversal, predicted x at t=5.0 must move LEFT (< 38.0), NOT dragged right by pre-gap history!
    assert preds[6].mean_xy[0] < 38.0
    assert preds[7].mean_xy[0] < preds[6].mean_xy[0]


def test_metrics_and_contract_sanity():
    y = np.array([50.0, 30.0])
    mean = np.array([51.0, 30.0])
    cov = np.diag([4.0, 4.0])
    nll = gaussian_nll_2d(y, mean, cov)
    assert math.isfinite(nll)
    hcov, harea = gaussian_hdr_coverage_and_area(y, mean, cov)
    assert hcov["50"] is True and hcov["90"] is True
    assert harea["90"] > harea["80"] > harea["50"] > 0

    rng = np.random.default_rng(7)
    samps = rng.multivariate_normal(mean, cov, size=128)
    es = energy_score_from_samples(y, samps)
    assert es > 0.0 and math.isfinite(es)

    poly = ProjectiveCamera(aim_x_m=15.0, aim_y_m=34.0, hfov_deg=35.0).visible_ground_polygon(clip_to_pitch=True)
    knll, kcov, karea = particle_kde_nll_and_hdr(y, samps, poly)
    assert math.isfinite(knll) and karea["90"] >= karea["50"] > 0

    # CausalProvenance violation must raise explicitly
    bad_rec = PredictionRecord(
        match_id="M", period=1, frame_id=10, timestamp_s=2.0, entity_id="E1",
        horizon_s=0.0, evidence_age_s=0.0, visibility_category=VIS_VISIBLE_DETECTED,
        method_id="test", config_id="test", abstained=False,
        mean_xy=mean, cov_xy=cov, samples_xy=None, sample_weights=None,
        provenance=CausalProvenance(1, 10, 15, 3.0),
    )
    with pytest.raises(ValueError, match="Causal violation"):
        bad_rec.validate()


def test_invariant3_no_future_event_inputs_and_b0_abstention_coverage():
    """Verify baseline signatures accept zero event data (Invariant 3) and B0 abstains on unobserved states."""
    import inspect

    for fn in (
        run_b0_abstain,
        run_b1_last_observed,
        run_b2_windowed_damped_cv,
        run_b3_ou_kalman,
        run_b4_ou_kalman_fov_complement,
    ):
        sig_params = set(inspect.signature(fn).parameters.keys())
        assert not any("event" in p.lower() for p in sig_params), f"{fn.__name__} unexpectedly accepts event inputs"

    fids = np.arange(10, dtype=np.int64)
    ts = fids * 0.2
    obs = np.full((10, 2), np.nan, dtype=np.float64)
    obs[:4] = np.array([40.0, 30.0])
    cats = np.array(
        [VIS_VISIBLE_DETECTED] * 4 + [VIS_CAMERA_EXCLUDED] * 4 + [VIS_IN_FOV_DETECTOR_MISS] * 2,
        dtype=object,
    )
    b0 = run_b0_abstain(
        match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats
    )
    assert all(not r.abstained for r in b0[:4])
    assert all(r.abstained and r.mean_xy is None for r in b0[4:])
