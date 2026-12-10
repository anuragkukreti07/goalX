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
    B4_METHOD_ID,
    FeasibleRegionUnavailableError,
    _condition_gaussian_on_fov_complement_detailed,
    _log_mvnorm_pdf,
    condition_gaussian_on_fov_complement,
    ou_discrete_matrices,
    run_b0_abstain,
    run_b1_last_observed,
    run_b2_windowed_damped_cv,
    run_b3_ou_kalman,
    run_b4_ou_kalman_fov_complement,
)
from evaluation.week2_metrics import (
    energy_score_from_samples,
    evaluate_predictions_for_match,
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
        assert np.all(rec.samples_xy[:, 0] >= -5.0) and np.all(rec.samples_xy[:, 0] <= 110.0)
        assert np.all(rec.samples_xy[:, 1] >= -5.0) and np.all(rec.samples_xy[:, 1] <= 73.0)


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

    poly = ProjectiveCamera(aim_x_m=15.0, aim_y_m=34.0, hfov_deg=35.0).visible_ground_polygon(clip_to_pitch=False)
    knll, kcov, karea, in_sup = particle_kde_nll_and_hdr(y, samps, poly, pitch_margin_m=5.0)
    assert in_sup is True and knll is not None and kcov is not None and karea is not None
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


# ---- Week 2 QA Closure Regression Tests ----

def _assert_valid_conditioned_output(
    mean: np.ndarray,
    cov: np.ndarray,
    pts: np.ndarray,
    weights: np.ndarray,
    forbidden_poly: np.ndarray,
    *,
    pitch_l: float = 105.0,
    pitch_w: float = 68.0,
    margin: float = 5.0,
) -> None:
    assert np.all(np.isfinite(pts)) and pts.ndim == 2 and pts.shape[1] == 2
    assert np.all(pts[:, 0] >= -margin - 1e-9) and np.all(pts[:, 0] <= pitch_l + margin + 1e-9)
    assert np.all(pts[:, 1] >= -margin - 1e-9) and np.all(pts[:, 1] <= pitch_w + margin + 1e-9)
    assert not np.any(points_in_polygon(pts, forbidden_poly)), "Particles violated forbidden FOV polygon"
    assert np.all(np.isfinite(weights)) and np.all(weights >= 0.0)
    assert abs(float(np.sum(weights)) - 1.0) <= 1e-6
    assert mean.shape == (2,) and np.all(np.isfinite(mean))
    assert cov.shape == (2, 2) and np.all(np.isfinite(cov))
    assert float(np.min(np.linalg.eigvalsh(0.5 * (cov + cov.T)))) >= -1e-9


def test_sampler_failure_modes_tiny_sliver_full_cover_and_multimodal():
    """Verify safe conditioning across normal, nearly-full, tiny-sliver, full-cover, and multimodal FOVs."""
    rng = np.random.default_rng(2026)
    cov = np.diag([25.0, 25.0])

    # 1. Normal camera policy
    normal_poly = ProjectiveCamera(aim_x_m=52.5, aim_y_m=34.0, hfov_deg=42.0).visible_ground_polygon(clip_to_pitch=False)
    res_norm = condition_gaussian_on_fov_complement(np.array([52.5, 34.0]), cov, normal_poly, pitch_margin_m=5.0, rng=rng)
    _assert_valid_conditioned_output(*res_norm, normal_poly, margin=5.0)

    # 2. Nearly full coverage leaving a 4m strip on the right apron (x in [106, 110])
    nearly_full = np.array([[-10.0, -10.0], [106.0, -10.0], [106.0, 80.0], [-10.0, 80.0]], dtype=np.float64)
    res_near = condition_gaussian_on_fov_complement(np.array([52.5, 34.0]), cov, nearly_full, pitch_margin_m=5.0, rng=rng)
    _assert_valid_conditioned_output(*res_near, nearly_full, margin=5.0)
    assert np.all(res_near[2][:, 0] > 106.0)

    # 3. Very small feasible corner sliver (x in [107, 110], y in [70, 73]) -> exercises deterministic grid fallback
    sliver_poly = np.array([[-10.0, -10.0], [107.0, -10.0], [107.0, 70.0], [120.0, 70.0], [120.0, 80.0], [-10.0, 80.0]], dtype=np.float64)
    # Convex rectangle covering everything except x > 107.5
    tiny_sliver_fov = np.array([[-10.0, -10.0], [107.5, -10.0], [107.5, 80.0], [-10.0, 80.0]], dtype=np.float64)
    res_sliver = condition_gaussian_on_fov_complement(np.array([100.0, 34.0]), np.diag([4.0, 4.0]), tiny_sliver_fov, pitch_margin_m=5.0, rng=rng)
    _assert_valid_conditioned_output(*res_sliver, tiny_sliver_fov, margin=5.0)
    assert np.all(res_sliver[2][:, 0] > 107.5)

    # 4. Full coverage of entire declared support [-5, 110] x [-5, 73] -> MUST raise explicitly, NEVER return invalid particles!
    full_cover_poly = np.array([[-20.0, -20.0], [130.0, -20.0], [130.0, 90.0], [-20.0, 90.0]], dtype=np.float64)
    with pytest.raises(FeasibleRegionUnavailableError, match="configured sampling/grid resolution"):
        condition_gaussian_on_fov_complement(np.array([52.5, 34.0]), cov, full_cover_poly, pitch_margin_m=5.0, rng=rng)

    # Verify run_b4 handles infeasible complement by emitting an explicit abstained record (not invalid particles!)
    fids = np.arange(4, dtype=np.int64)
    ts = fids * 0.2
    obs = np.array([[52.5, 34.0], [52.5, 34.0], [np.nan, np.nan], [np.nan, np.nan]], dtype=np.float64)
    cats = np.array([VIS_VISIBLE_DETECTED, VIS_VISIBLE_DETECTED, VIS_CAMERA_EXCLUDED, VIS_CAMERA_EXCLUDED], dtype=object)
    base_cam = simulate_camera_trajectory(fids, ts, np.tile([52.5, 34.0], (4, 1)), np.ones(4, dtype=bool), DEFAULT_CAMERA_POLICIES["medium_broadcast"], seed=1)
    for cs in base_cam:
        cs.unclipped_polygon_pitch = full_cover_poly
    path_counts: dict[str, int] = {}
    b4_infeas = run_b4_ou_kalman_fov_complement(
        match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats, camera_states=base_cam, path_counts_out=path_counts
    )
    assert path_counts.get("abstained_unresolved_complement") == 2
    for k in (2, 3):
        assert b4_infeas[k].abstained is True
        assert b4_infeas[k].mean_xy is None and b4_infeas[k].samples_xy is None
        assert b4_infeas[k].distribution_type == "abstained_infeasible_complement"
        assert b4_infeas[k].abstention_reason == "no_feasible_point_at_configured_resolution"
        assert b4_infeas[k].uses_oracle_visibility_category is True

    # 5. Multimodal feasible region: wide central strip splits Gaussian into left (<35m) and right (>70m) modes
    center_fov = np.array([[35.0, -10.0], [70.0, -10.0], [70.0, 80.0], [35.0, 80.0]], dtype=np.float64)
    res_multi = _condition_gaussian_on_fov_complement_detailed(
        np.array([52.5, 34.0]), np.diag([400.0, 100.0]), center_fov, pitch_margin_m=5.0, n_particles=256, rng=rng
    )
    assert res_multi.sampling_path == "importance_sampling"
    _assert_valid_conditioned_output(res_multi.mean_xy, res_multi.cov_xy, res_multi.samples_xy, res_multi.sample_weights, center_fov, margin=5.0)
    left_frac = float(np.mean(res_multi.samples_xy[:, 0] < 35.0))
    right_frac = float(np.mean(res_multi.samples_xy[:, 0] > 70.0))
    assert left_frac > 0.25 and right_frac > 0.25, f"Expected bimodal split, got left={left_frac}, right={right_frac}"


def test_deterministic_grid_fallback_actually_entered_and_matches_quadrature_weights():
    """Explicitly exercise the grid-only fallback (both 0 random hits and <16 random hits) and verify quadrature weights."""
    # Geometry: cover everything except a tiny 0.55m x 1.0m strip at x in (109.45, 110.0], y in [-5, 73]
    # Wait: even cleaner, leave a tiny feasible corner rectangle via convex half-plane cut:
    # A convex quadrilateral covering all of [-5, 110] x [-5, 73] EXCEPT the top-right triangle/corner
    # where x + y > 181.9 (in [-5, 110] x [-5, 73], max x+y = 183.0 -> corner triangle area = 0.5 * 1.1^2 = 0.605 m^2!)
    # Area ratio = 0.605 / 8970 = 6.7e-5 -> with mean far away at (40, 30), cov=diag(4, 4), stochastic hits << 16 (typically 0).
    corner_cut_fov = np.array(
        [[-20.0, -20.0], [130.0, -20.0], [130.0, 51.9], [91.9, 90.0], [-20.0, 90.0]],
        dtype=np.float64,
    )
    # Check mathematically: along edge (130, 51.9) -> (91.9, 90.0), x + y = 181.9!
    # Inside [-5, 110] x [-5, 73], points with x + y > 181.9 lie strictly outside `corner_cut_fov`.
    mean_far = np.array([40.0, 30.0], dtype=np.float64)
    cov_tight = np.diag([4.0, 4.0])

    # Case A: Zero stochastic hits, deterministic grid fallback entered exclusively
    res_a1 = _condition_gaussian_on_fov_complement_detailed(
        mean_far, cov_tight, corner_cut_fov, pitch_margin_m=5.0, n_particles=256, max_attempts=2, rng=np.random.default_rng(101)
    )
    res_a2 = _condition_gaussian_on_fov_complement_detailed(
        mean_far, cov_tight, corner_cut_fov, pitch_margin_m=5.0, n_particles=256, max_attempts=2, rng=np.random.default_rng(101)
    )
    assert res_a1.sampling_path == "deterministic_grid_fallback"
    assert res_a1.stochastic_feasible_count == 0
    assert res_a1.grid_feasible_count > 0
    _assert_valid_conditioned_output(res_a1.mean_xy, res_a1.cov_xy, res_a1.samples_xy, res_a1.sample_weights, corner_cut_fov, margin=5.0)
    # Reproducible for fixed seed
    assert np.allclose(res_a1.samples_xy, res_a2.samples_xy)
    assert np.allclose(res_a1.mean_xy, res_a2.mean_xy)

    # Verify EVERY returned particle is an exact deterministic grid point (zero stochastic mixing!)
    step = float(res_a1.grid_step_used_m)
    xs = np.arange(-5.0 + 0.5 * step, 110.0, step)
    ys = np.arange(-5.0 + 0.5 * step, 73.0, step)
    gx, gy = np.meshgrid(xs, ys)
    grid_all = np.column_stack([gx.ravel(), gy.ravel()])
    grid_ok = grid_all[~points_in_polygon(grid_all, corner_cut_fov)]
    assert len(grid_ok) == res_a1.grid_feasible_count
    grid_set = {(round(float(p[0]), 6), round(float(p[1]), 6)) for p in grid_ok}
    for pt in res_a1.samples_xy:
        assert (round(float(pt[0]), 6), round(float(pt[1]), 6)) in grid_set

    # Verify resampled particle frequencies match exact analytical Gaussian grid-quadrature target weights!
    # Use a wider covariance so multiple grid points receive non-trivial weight, with a small corner (area ~1.5 m^2)
    cov_wide = np.diag([900.0, 900.0])
    mean_corner_bias = np.array([108.0, 72.5], dtype=np.float64)
    # Small corner x + y > 181.2 -> feasible points exist on 1.0 m grid, while stochastic hits with small n_particles/narrow strip stay < 16
    res_w = _condition_gaussian_on_fov_complement_detailed(
        np.array([10.0, 10.0]), np.diag([4.0, 4.0]), corner_cut_fov,
        pitch_margin_m=5.0, n_particles=512, max_attempts=1, grid_fallback_step_m=0.25, rng=np.random.default_rng(77),
    )
    assert res_w.sampling_path == "deterministic_grid_fallback"
    assert res_w.stochastic_feasible_count < 16
    # Use moderate variance centered near corner on a zero-stochastic-hit setup? Instead check exact quadrature on res_w with wider cov:
    cov_quad = np.diag([1600.0, 1600.0])
    # Mean at (0, 0) with std=40m -> Gaussian density drops smoothly across the feasible corner points at (109..110, 72..73),
    # while P(x+y > 181.9) < 1e-4 so stochastic hits remain < 16!
    res_q = _condition_gaussian_on_fov_complement_detailed(
        np.array([0.0, 0.0]), cov_quad, corner_cut_fov,
        pitch_margin_m=5.0, n_particles=512, max_attempts=1, grid_fallback_step_m=0.25, rng=np.random.default_rng(55),
    )
    assert res_q.sampling_path == "deterministic_grid_fallback"
    assert res_q.stochastic_feasible_count < 16
    # Compute analytical grid-quadrature target weights over the exact feasible 0.25 m grid
    xs_q = np.arange(-5.0 + 0.125, 110.0, 0.25)
    ys_q = np.arange(-5.0 + 0.125, 73.0, 0.25)
    gxq, gyq = np.meshgrid(xs_q, ys_q)
    gq_all = np.column_stack([gxq.ravel(), gyq.ravel()])
    gq_ok = gq_all[~points_in_polygon(gq_all, corner_cut_fov)]
    log_p_q = _log_mvnorm_pdf(gq_ok, np.array([0.0, 0.0]), cov_quad)
    log_p_q -= float(np.max(log_p_q))
    w_true = np.exp(log_p_q)
    w_true /= float(np.sum(w_true))
    true_mean = np.sum(w_true[:, None] * gq_ok, axis=0)
    # Systematic resampling of 512 particles from exact discrete weights matches true_mean tightly!
    assert np.allclose(res_q.mean_xy, true_mean, atol=0.05)

    # Case B: Small nonzero stochastic hits (0 < stochastic_feasible_count < 16) MUST still discard stochastic samples!
    # Cut corner x + y > 179.0 (area = 0.5 * 4^2 = 8 m^2; uniform hit prob ~8/8970 -> ~1-3 hits in 1 attempt!)
    corner_mid_fov = np.array(
        [[-20.0, -20.0], [130.0, -20.0], [130.0, 49.0], [89.0, 90.0], [-20.0, 90.0]],
        dtype=np.float64,
    )
    # Find deterministic seed yielding 1 <= stochastic_feasible_count < 16
    res_b = None
    for s in range(50):
        cand_res = _condition_gaussian_on_fov_complement_detailed(
            np.array([20.0, 20.0]), np.diag([4.0, 4.0]), corner_mid_fov,
            pitch_margin_m=5.0, n_particles=256, max_attempts=1, grid_fallback_step_m=1.0, rng=np.random.default_rng(s),
        )
        if 0 < cand_res.stochastic_feasible_count < 16:
            res_b = cand_res
            break
    assert res_b is not None, "Expected at least one seed with 0 < stochastic_feasible_count < 16"
    assert res_b.sampling_path == "deterministic_grid_fallback"
    # Verify ZERO stochastic samples leaked into res_b.samples_xy (all particles lie strictly on the 1.0 m grid!)
    xs_1 = np.arange(-4.5, 110.0, 1.0)
    ys_1 = np.arange(-4.5, 73.0, 1.0)
    gx1, gy1 = np.meshgrid(xs_1, ys_1)
    g1_ok = np.column_stack([gx1.ravel(), gy1.ravel()])
    g1_ok = g1_ok[~points_in_polygon(g1_ok, corner_mid_fov)]
    g1_set = {(round(float(p[0]), 6), round(float(p[1]), 6)) for p in g1_ok}
    for pt in res_b.samples_xy:
        assert (round(float(pt[0]), 6), round(float(pt[1]), 6)) in g1_set, "Stochastic candidate leaked into grid fallback!"


def test_nonempty_subresolution_sliver_abstains_without_claiming_empty_complement():
    """A mathematically nonempty sliver finer than 0.25m grid resolution must abstain accurately."""
    # Corner cut x + y > 182.92 inside [-5, 110] x [-5, 73]:
    # Point (109.98, 72.98) has x + y = 182.96 > 182.92 -> strictly feasible (complement is NONEMPTY!).
    # Nearest 0.25m grid center is (109.875, 72.875) with x + y = 182.75 <= 182.92 -> unresolvable on 0.25m grid!
    subres_fov = np.array(
        [[-20.0, -20.0], [130.0, -20.0], [130.0, 52.92], [92.92, 90.0], [-20.0, 90.0]],
        dtype=np.float64,
    )
    # Confirm mathematical nonemptiness of complement
    witness = np.array([109.98, 72.98])
    assert not bool(points_in_polygon(witness, subres_fov))

    with pytest.raises(FeasibleRegionUnavailableError) as exc_info:
        _condition_gaussian_on_fov_complement_detailed(
            np.array([40.0, 30.0]), np.diag([4.0, 4.0]), subres_fov,
            pitch_margin_m=5.0, n_particles=128, max_attempts=1, rng=np.random.default_rng(12),
        )
    msg = str(exc_info.value)
    assert "configured sampling/grid resolution" in msg
    assert "no feasible off-screen complement region exists" not in msg

    # Verify run_b4 abstains cleanly with accurate resolution-bounded reason
    fids = np.arange(3, dtype=np.int64)
    ts = fids * 0.2
    obs = np.array([[40.0, 30.0], [40.0, 30.0], [np.nan, np.nan]], dtype=np.float64)
    cats = np.array([VIS_VISIBLE_DETECTED, VIS_VISIBLE_DETECTED, VIS_CAMERA_EXCLUDED], dtype=object)
    cams = simulate_camera_trajectory(fids, ts, np.tile([40.0, 30.0], (3, 1)), np.ones(3, dtype=bool), DEFAULT_CAMERA_POLICIES["medium_broadcast"], seed=2)
    for cs in cams:
        cs.unclipped_polygon_pitch = subres_fov
    b4 = run_b4_ou_kalman_fov_complement(
        match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats, camera_states=cams
    )
    assert b4[2].abstained is True
    assert b4[2].distribution_type == "abstained_infeasible_complement"
    assert b4[2].abstention_reason == "no_feasible_point_at_configured_resolution"


def test_kde_hdr_support_consistency_and_out_of_support_reporting():
    """Verify KDE/HDR normalizes on [-margin, L+margin]x[-margin, W+margin] \\ V_t and reports out-of-support targets."""
    fov = np.array([[30.0, -10.0], [80.0, -10.0], [80.0, 80.0], [30.0, 80.0]], dtype=np.float64)
    rng = np.random.default_rng(17)
    # Samples concentrated in the left off-pitch apron x in [-4.5, -1.5] (inside +/-5m support, outside [0, 105])
    samps = np.column_stack([rng.uniform(-4.5, -1.5, size=128), rng.uniform(30.0, 38.0, size=128)])

    # Target inside +/-5m apron (x = -3.0 m) MUST be representable and yield finite NLL & valid HDR!
    y_apron = np.array([-3.0, 34.0])
    nll_in, hcov_in, harea_in, is_in = particle_kde_nll_and_hdr(y_apron, samps, fov, pitch_margin_m=5.0)
    assert is_in is True and nll_in is not None and math.isfinite(nll_in)
    assert hcov_in is not None and hcov_in["90"] is True
    assert harea_in is not None and harea_in["90"] >= harea_in["50"] > 0.0

    # Target strictly outside +/-5m support (x = -6.5 m) MUST be flagged out-of-support (not hidden or bogus density!)
    y_oos = np.array([-6.5, 34.0])
    nll_out, hcov_out, harea_out, is_in_oos = particle_kde_nll_and_hdr(y_oos, samps, fov, pitch_margin_m=5.0)
    assert is_in_oos is False and nll_out is None and hcov_out is None and harea_out is None


def test_oracle_flag_present_on_b4_and_absent_on_b0_to_b3():
    """Verify uses_oracle_visibility_category is True on B4 (all states) and False on B0-B3."""
    fids, ts, ball, bobs = _synthetic_ball_timeline(15)
    cams = simulate_camera_trajectory(fids, ts, ball, bobs, DEFAULT_CAMERA_POLICIES["medium_broadcast"], seed=9)
    obs = np.full((15, 2), np.nan, dtype=np.float64)
    obs[2:6] = np.array([25.0, 34.0])
    cats = np.array(
        [VIS_CAMERA_EXCLUDED] * 2
        + [VIS_VISIBLE_DETECTED] * 4
        + [VIS_IN_FOV_DETECTOR_MISS] * 3
        + [VIS_CAMERA_EXCLUDED] * 6,
        dtype=object,
    )
    non_oracle = [
        run_b0_abstain(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats),
        run_b1_last_observed(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats),
        run_b2_windowed_damped_cv(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats),
        run_b3_ou_kalman(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats),
    ]
    for preds in non_oracle:
        assert all(r.uses_oracle_visibility_category is False for r in preds)

    b4 = run_b4_ou_kalman_fov_complement(
        match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats, camera_states=cams
    )
    assert all(r.uses_oracle_visibility_category is True for r in b4)
    assert all(r.method_id == B4_METHOD_ID for r in b4)


def test_coverage_reporting_separates_overall_conditional_cold_start_and_exceeds_age():
    """Verify evaluate_predictions_for_match reports overall vs conditional coverage, cold-start, excluded ages, and OOS."""
    # Timeline at 1 Hz (0..15 s): steps 0-1 cold-start offscreen; step 2 visible; steps 3-15 offscreen (ages 1..13 s)
    fids = np.arange(16, dtype=np.int64)
    ts = fids.astype(np.float64)
    ball = np.tile(np.array([90.0, 34.0]), (16, 1))
    cams = simulate_camera_trajectory(fids, ts, ball, np.ones(16, dtype=bool), DEFAULT_CAMERA_POLICIES["tight_follow"], seed=3)
    obs = np.full((16, 2), np.nan, dtype=np.float64)
    obs[2] = np.array([15.0, 34.0])
    cats = np.array([VIS_CAMERA_EXCLUDED] * 2 + [VIS_VISIBLE_DETECTED] + [VIS_CAMERA_EXCLUDED] * 13, dtype=object)

    b4_recs = run_b4_ou_kalman_fov_complement(
        match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats, camera_states=cams
    )
    # Build GT lookup with composite period keys (period, frame_id, entity_id) and (period, frame_id)
    gt_lookup = {}
    off_recs = []
    for k, rec in enumerate(b4_recs):
        if cats[k] == VIS_CAMERA_EXCLUDED:
            gt_lookup[(1, int(fids[k]), "E1")] = np.array([-7.0, 34.0]) if k == 5 else np.array([15.0, 34.0])
            off_recs.append(rec)
    cam_by_fid = {(1, cs.frame_id): cs for cs in cams}

    res = evaluate_predictions_for_match(off_recs, gt_lookup, cam_by_fid, max_age_s=10.0)[VIS_CAMERA_EXCLUDED]
    assert res["total_eligible_targets"] == 15
    assert res["cold_start_targets"] == 2
    assert res["within_age_window_targets"] == 10  # ages 1..10 s
    assert res["exceeds_age_window_targets"] == 3  # ages 11, 12, 13 s
    assert res["predicted_targets_within_age_window"] == 10
    assert res["predicted_targets_all_eligible"] == 13
    assert res["conditional_prediction_coverage_within_age_window"] == pytest.approx(10 / 12, abs=1e-5)
    assert res["within_age_window_nonzero_history_coverage"] == pytest.approx(1.0)
    assert res["overall_prediction_coverage_all_eligible"] == pytest.approx(13 / 15, abs=1e-5)
    assert res["excluded_age_distribution_s"]["count"] == 3
    assert res["excluded_age_distribution_s"]["min"] == pytest.approx(11.0)
    assert res["excluded_age_distribution_s"]["max"] == pytest.approx(13.0)
    assert res["out_of_support_targets"] == 1
    assert res["out_of_support_rate"] == pytest.approx(0.1)


def test_decoupled_ou_kalman_matches_4x4_matrix_formulation():
    """Verify fast decoupled scalar run_b3_ou_kalman matches explicit 4x4 Joseph-form OU-Kalman to 1e-11."""
    ts = np.array([0.0, 0.2, 0.4, 0.9, 1.1, 1.5, 2.5, 4.0], dtype=np.float64)
    fids = np.arange(len(ts), dtype=np.int64)
    obs = np.array(
        [[10.0, 20.0], [11.2, 20.5], [np.nan, np.nan], [14.5, 22.1], [15.0, 22.8], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]],
        dtype=np.float64,
    )
    cats = np.array([VIS_VISIBLE_DETECTED if np.all(np.isfinite(p)) else VIS_CAMERA_EXCLUDED for p in obs], dtype=object)
    cfg = B3Config(theta=0.45, sigma_a=2.7, sigma_meas=0.35, init_vel_std_mps=4.0)
    preds = run_b3_ou_kalman(match_id="M", period=1, entity_id="E1", frame_ids=fids, timestamps_s=ts, obs_xy=obs, visibility_categories=cats, cfg=cfg)

    # Independent 4x4 reference Joseph-form Kalman filter
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
    R = np.eye(2) * (cfg.sigma_meas ** 2)
    I4 = np.eye(4)
    x = np.array([obs[0, 0], obs[0, 1], 0.0, 0.0], dtype=np.float64)
    P = np.diag([cfg.sigma_meas ** 2, cfg.sigma_meas ** 2, cfg.init_vel_std_mps ** 2, cfg.init_vel_std_mps ** 2])
    assert np.allclose(preds[0].mean_xy, x[:2], atol=1e-11)
    assert np.allclose(preds[0].cov_xy, P[:2, :2], atol=1e-11)
    for k in range(1, len(ts)):
        F, Q = ou_discrete_matrices(float(ts[k] - ts[k - 1]), cfg.theta, cfg.sigma_a)
        x = F @ x
        P = 0.5 * ((F @ P @ F.T + Q) + (F @ P @ F.T + Q).T)
        if np.all(np.isfinite(obs[k])):
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ (obs[k] - H @ x)
            P = (I4 - K @ H) @ P @ (I4 - K @ H).T + K @ R @ K.T
        assert np.allclose(preds[k].mean_xy, x[:2], atol=1e-11)
        assert np.allclose(preds[k].cov_xy, P[:2, :2], atol=1e-11)
