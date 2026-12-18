"""Week 5 deterministic tests for camera-geometry uncertainty, leakage isolation, causality, and numerical stability."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.contract import CausalProvenance, PredictionRecord
from baselines.negative_evidence import (
    NegativeEvidenceConfig,
    build_negative_evidence_prediction_records,
    update_single_gaussian_with_negative_evidence,
)
from evaluation.week2_metrics import gaussian_hdr_coverage_and_area, gaussian_nll_2d
from visibility.camera import ProjectiveCamera
from visibility.camera_uncertainty import (
    CAMERA_NOISE_PRESETS,
    EstimatedCameraObservation,
    block_permute_estimated_cameras_for_control,
    camera_inclusion_probability,
    permute_estimated_cameras_for_control,
    shift_estimated_cameras_for_control,
    simulate_estimated_camera_observations,
)
from visibility.policies import DEFAULT_CAMERA_POLICIES, simulate_camera_trajectory
from visibility.visibility_sim import VIS_CAMERA_EXCLUDED, VIS_IN_FOV_DETECTOR_MISS


def _make_true_cams(n: int = 30):
    fids = np.arange(n, dtype=np.int64)
    ts = fids * 0.2
    ball_xy = np.column_stack([np.linspace(30.0, 75.0, n), np.full(n, 34.0)])
    ball_obs = np.ones(n, dtype=bool)
    return simulate_camera_trajectory(fids, ts, ball_xy, ball_obs, DEFAULT_CAMERA_POLICIES["medium_broadcast"], seed=42)


def test_estimated_camera_observation_is_sanitized_and_strictly_causal():
    """EstimatedCameraObservation must strip simulator ball_input and depend causally only on <= t."""
    cams_a = _make_true_cams(30)
    # Mutate ball trajectory strictly after t_cut=15
    fids = np.arange(30, dtype=np.int64)
    ts = fids * 0.2
    ball_b = np.column_stack([np.linspace(30.0, 75.0, 30), np.full(30, 34.0)])
    ball_b[16:, 0] = 10.0
    cams_b = simulate_camera_trajectory(fids, ts, ball_b, np.ones(30, dtype=bool), DEFAULT_CAMERA_POLICIES["medium_broadcast"], seed=42)

    est_a = simulate_estimated_camera_observations(cams_a, CAMERA_NOISE_PRESETS["realistic_primary"], seed=5001)
    est_b = simulate_estimated_camera_observations(cams_b, CAMERA_NOISE_PRESETS["realistic_primary"], seed=5001)

    for k in range(30):
        assert not hasattr(est_a[k], "ball_input_x_m")
        assert not hasattr(est_a[k], "ball_input_y_m")
        assert est_a[k].is_exact_camera_oracle is False
        if k <= 15:
            assert est_a[k].est_aim_x_m == pytest.approx(est_b[k].est_aim_x_m, abs=1e-12)
            assert est_a[k].est_hfov_deg == pytest.approx(est_b[k].est_hfov_deg, abs=1e-12)
            np.testing.assert_allclose(est_a[k].est_homography_pitch_to_img, est_b[k].est_homography_pitch_to_img, atol=1e-12)

    est_ora = simulate_estimated_camera_observations(cams_a[:5], CAMERA_NOISE_PRESETS["exact_oracle"], seed=5001)
    assert all(c.is_exact_camera_oracle is True for c in est_ora)


def test_projective_inclusion_probability_boundary_and_horizon_properties():
    """q_t(x) must lie in [0, 1], be ~1 at aim, ~0.5 on edge, ~0 far outside, and soften with sigma."""
    cam = ProjectiveCamera(aim_x_m=52.5, aim_y_m=34.0, hfov_deg=42.0)
    H = cam.homography_pitch_to_img()
    poly = cam.visible_ground_polygon(clip_to_pitch=False)
    est_tight = EstimatedCameraObservation(
        frame_id=0, timestamp_s=0.0, preset_id="tight_b", est_aim_x_m=52.5, est_aim_y_m=34.0,
        est_hfov_deg=42.0, est_roll_deg=0.0, est_homography_pitch_to_img=H,
        est_unclipped_polygon_pitch=poly, boundary_sigma_u=0.02, boundary_sigma_v=0.02,
        is_exact_camera_oracle=False,
    )
    est_soft = EstimatedCameraObservation(
        frame_id=0, timestamp_s=0.0, preset_id="soft_b", est_aim_x_m=52.5, est_aim_y_m=34.0,
        est_hfov_deg=42.0, est_roll_deg=0.0, est_homography_pitch_to_img=H,
        est_unclipped_polygon_pitch=poly, boundary_sigma_u=0.12, boundary_sigma_v=0.12,
        is_exact_camera_oracle=False,
    )
    # Map exact right-edge center (u=1.0, v=0.0) onto pitch
    edge_pt, _ = cam.project_img_to_pitch(np.array([1.0, 0.0]))
    pts = np.array([
        [52.5, 34.0],     # aim center -> inside
        edge_pt,          # exact frustum edge -> ~0.5
        [2.0, 34.0],      # far left -> outside
        [103.0, 34.0],    # far right -> outside
        [52.5, 110.0],    # behind camera -> w <= 0 -> 0.0
    ])
    qt = camera_inclusion_probability(pts, est_tight)
    qs = camera_inclusion_probability(pts, est_soft)
    assert np.all((qt >= 0.0) & (qt <= 1.0))
    assert np.all((qs >= 0.0) & (qs <= 1.0))
    assert qt[0] > 0.999 and qs[0] > 0.999
    assert qt[1] == pytest.approx(0.5, abs=0.02)
    assert qs[1] == pytest.approx(0.5, abs=0.02)
    assert qt[2] < 1e-4 and qt[3] < 1e-4
    assert qt[4] == 0.0 and qs[4] == 0.0


def test_zero_negative_evidence_reproduces_gaussian_prior_exactly():
    """Setting strength=0.0 must reproduce prior mean, covariance, exact NLL, and HDR bit-for-bit."""
    cams = _make_true_cams(5)
    est = simulate_estimated_camera_observations(cams, CAMERA_NOISE_PRESETS["realistic_primary"], seed=5001)[0]
    mu = np.array([45.0, 30.0])
    cov = np.array([[25.0, 4.0], [4.0, 16.0]])
    y = np.array([48.0, 33.0])

    cfg0 = NegativeEvidenceConfig(p_det=0.85, strength=0.0)
    out = update_single_gaussian_with_negative_evidence(mu, cov, est, cfg0, y_eval=y, compute_hdr=True)
    np.testing.assert_allclose(out["mean_xy"], mu, atol=1e-12)
    np.testing.assert_allclose(out["cov_xy"], cov, atol=1e-12)
    assert out["Z_t"] == pytest.approx(1.0, abs=1e-12)
    assert out["nll_exact_nats"] == pytest.approx(gaussian_nll_2d(y, mu, cov), abs=1e-12)
    exp_cov, exp_area = gaussian_hdr_coverage_and_area(y, mu, cov)
    for k in ("50", "80", "90", "95"):
        assert out["hdr_cov"][k] == exp_cov[k]
        assert out["hdr_area_m2"][k] == pytest.approx(exp_area[k], rel=1e-6)


def test_negative_evidence_reduces_fov_mass_preserves_in_fov_support_and_normalizes():
    """Boundary-straddling prior shifts outward; centered in-FOV prior stays valid/positive; density integrates to 1."""
    cam = ProjectiveCamera(aim_x_m=52.5, aim_y_m=34.0, hfov_deg=42.0)
    H = cam.homography_pitch_to_img()
    poly = cam.visible_ground_polygon(clip_to_pitch=False)
    est = EstimatedCameraObservation(
        frame_id=0, timestamp_s=0.0, preset_id="realistic_primary", est_aim_x_m=52.5, est_aim_y_m=34.0,
        est_hfov_deg=42.0, est_roll_deg=0.0, est_homography_pitch_to_img=H,
        est_unclipped_polygon_pitch=poly, boundary_sigma_u=0.09, boundary_sigma_v=0.09,
        is_exact_camera_oracle=False,
    )
    cfg = NegativeEvidenceConfig(p_det=0.85, strength=1.0)

    # 1. Prior straddling the right frustum edge -> posterior mean shifts right (outward) & mass in FOV drops!
    edge_pt, _ = cam.project_img_to_pitch(np.array([1.0, 0.0]))
    cov = np.diag([36.0, 25.0])
    out_edge = update_single_gaussian_with_negative_evidence(edge_pt, cov, est, cfg, y_eval=edge_pt + np.array([5.0, 0.0]), compute_hdr=True)
    assert out_edge["post_mass_in_est_fov"] < out_edge["prior_mass_in_est_fov"] - 0.15
    assert out_edge["mean_xy"][0] > edge_pt[0] + 1.5
    eigs = np.linalg.eigvalsh(out_edge["cov_xy"])
    assert np.all(eigs > 1e-6)

    # 2a. Deep-center in-FOV prior -> soft Bayes automatically keeps prior intact (L/Z ~ 1, zero harm to short in-FOV misses)
    mu_in = np.array([52.5, 34.0])
    cov_in = np.diag([4.0, 4.0])
    out_soft_in = update_single_gaussian_with_negative_evidence(mu_in, cov_in, est, cfg, y_eval=mu_in, compute_hdr=True)
    assert out_soft_in["Z_t"] >= 0.14  # >= 1 - p_det = 0.15
    assert np.isfinite(out_soft_in["nll_exact_nats"])
    np.testing.assert_allclose(out_soft_in["mean_xy"], mu_in, atol=1e-2)

    # 2b. Near-boundary in-FOV detector miss (prior straddles boundary while true player is inside FOV):
    # soft model preserves finite positive support, whereas hard_mask_mode catastrophically explodes NLL!
    y_near_in = edge_pt - np.array([2.5, 0.0])
    out_soft_near = update_single_gaussian_with_negative_evidence(y_near_in, np.diag([25.0, 16.0]), est, cfg, y_eval=y_near_in, compute_hdr=True)
    out_hard_near = update_single_gaussian_with_negative_evidence(
        y_near_in, np.diag([25.0, 16.0]), est, NegativeEvidenceConfig(hard_mask_mode=True), y_eval=y_near_in, compute_hdr=True
    )
    assert out_soft_near["nll_exact_nats"] < 7.0
    assert out_hard_near["nll_exact_nats"] > out_soft_near["nll_exact_nats"] + 8.0

    # 3. Direct numerical integration check: posterior density p_post(x) integrates to ~1.000 on R^2!
    xs = np.linspace(edge_pt[0] - 28.0, edge_pt[0] + 28.0, 120)
    ys = np.linspace(edge_pt[1] - 24.0, edge_pt[1] + 24.0, 100)
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    q_g = camera_inclusion_probability(grid, est)
    like_g = 1.0 - 0.85 * q_g
    diff = grid - edge_pt[None, :]
    gauss_g = np.exp(-0.5 * (diff[:, 0] ** 2 / 36.0 + diff[:, 1] ** 2 / 25.0)) / (2.0 * np.pi * 6.0 * 5.0)
    integral = float(np.sum((like_g * gauss_g) / out_edge["Z_t"]) * dx * dy)
    assert integral == pytest.approx(1.0, abs=0.01)


def test_non_oracle_category_invariance_and_shuffled_camera_control():
    """Swapping visibility_category labels must NEVER alter predictions; shuffled-camera control permutes H_est."""
    cams = _make_true_cams(10)
    est = simulate_estimated_camera_observations(cams, CAMERA_NOISE_PRESETS["realistic_primary"], seed=5001)
    est_lookup = {(1, c.frame_id): c for c in est}

    recs_off, recs_miss = [], []
    prov = CausalProvenance(10, 0, 2, 0.4)
    for k in range(3, 10):
        base_kw = dict(
            match_id="SYN", period=1, frame_id=k, timestamp_s=k * 0.2, entity_id="P0",
            horizon_s=1.0, evidence_age_s=1.0, method_id="B5", config_id="c",
            abstained=False, mean_xy=np.array([65.0, 34.0]), cov_xy=np.diag([25.0, 25.0]),
            samples_xy=None, sample_weights=None, provenance=prov,
            uses_oracle_visibility_category=False, distribution_type="gaussian",
        )
        recs_off.append(PredictionRecord(visibility_category=VIS_CAMERA_EXCLUDED, **base_kw))
        recs_miss.append(PredictionRecord(visibility_category=VIS_IN_FOV_DETECTOR_MISS, **base_kw))

    cfg = NegativeEvidenceConfig(p_det=0.85, strength=1.0)
    out_off = build_negative_evidence_prediction_records(recs_off, est_lookup, cfg, seed=77)
    out_miss = build_negative_evidence_prediction_records(recs_miss, est_lookup, cfg, seed=77)
    for ro, rm in zip(out_off, out_miss):
        ro.validate()
        assert ro.uses_oracle_visibility_category is False
        assert rm.uses_oracle_visibility_category is False
        np.testing.assert_allclose(ro.mean_xy, rm.mean_xy, atol=1e-12)
        np.testing.assert_allclose(ro.cov_xy, rm.cov_xy, atol=1e-12)
        np.testing.assert_allclose(ro.samples_xy, rm.samples_xy, atol=1e-12)

    shuf = permute_estimated_cameras_for_control(est, seed=202650)
    assert [c.frame_id for c in shuf] == [c.frame_id for c in est]
    assert [c.timestamp_s for c in shuf] == [c.timestamp_s for c in est]
    assert any(abs(a.est_aim_x_m - b.est_aim_x_m) > 1.0 for a, b in zip(est, shuf))


def test_temporally_smooth_camera_controls_preserve_marginal_and_smoothness():
    """Circular-shift and block-permutation controls preserve timestamps, marginal geometry, and smoothness while misaligning state."""
    n = 120
    fids = np.arange(n, dtype=np.int64)
    ts = fids * 0.2
    # Realistic smooth back-and-forth sweep across the pitch
    ball_xy = np.column_stack([52.5 + 38.0 * np.sin(2.0 * np.pi * ts / 24.0), 34.0 + 15.0 * np.cos(2.0 * np.pi * ts / 18.0)])
    cams = simulate_camera_trajectory(fids, ts, ball_xy, np.ones(n, dtype=bool), DEFAULT_CAMERA_POLICIES["medium_broadcast"], seed=42)
    est = simulate_estimated_camera_observations(cams, CAMERA_NOISE_PRESETS["realistic_primary"], seed=5001)

    shifted = shift_estimated_cameras_for_control(est, shift_steps=40)
    blocked = block_permute_estimated_cameras_for_control(est, block_steps=20, seed=202652)
    full_shuf = permute_estimated_cameras_for_control(est, seed=202650)

    orig_multiset = sorted((round(c.est_aim_x_m, 9), round(c.est_aim_y_m, 9), round(c.est_hfov_deg, 9)) for c in est)
    for ctrl in (shifted, blocked, full_shuf):
        assert [c.frame_id for c in ctrl] == [c.frame_id for c in est]
        assert [c.timestamp_s for c in ctrl] == [c.timestamp_s for c in est]
        ctrl_multiset = sorted((round(c.est_aim_x_m, 9), round(c.est_aim_y_m, 9), round(c.est_hfov_deg, 9)) for c in ctrl)
        assert ctrl_multiset == orig_multiset

    def _mean_step_jump(seq):
        return float(np.mean([abs(seq[i + 1].est_aim_x_m - seq[i].est_aim_x_m) for i in range(len(seq) - 1)]))

    def _mean_misalignment(seq_a, seq_b):
        return float(np.mean([abs(a.est_aim_x_m - b.est_aim_x_m) for a, b in zip(seq_a, seq_b)]))

    jump_orig = _mean_step_jump(est)
    jump_shift = _mean_step_jump(shifted)
    jump_block = _mean_step_jump(blocked)
    jump_full = _mean_step_jump(full_shuf)

    # Smooth controls retain step-to-step smoothness far better than full frame-wise permutation
    assert jump_shift < 3.0 * jump_orig + 0.5
    assert jump_block < 0.35 * jump_full
    assert jump_shift < 0.25 * jump_full
    # Both genuinely break temporal alignment with the current pitch state
    assert _mean_misalignment(est, shifted) > 10.0
    assert _mean_misalignment(est, blocked) > 10.0


def test_gauss_hermite_numerical_convergence_boundary_and_anisotropic():
    """9x9 vs 17x17 Gauss-Hermite quadrature must closely agree on Z_t, moments, NLL, and Energy Score."""
    cam = ProjectiveCamera(aim_x_m=52.5, aim_y_m=34.0, hfov_deg=42.0)
    H = cam.homography_pitch_to_img()
    poly = cam.visible_ground_polygon(clip_to_pitch=False)
    est = EstimatedCameraObservation(
        frame_id=0, timestamp_s=0.0, preset_id="realistic_primary", est_aim_x_m=52.5, est_aim_y_m=34.0,
        est_hfov_deg=42.0, est_roll_deg=0.0, est_homography_pitch_to_img=H,
        est_unclipped_polygon_pitch=poly, boundary_sigma_u=0.09, boundary_sigma_v=0.09,
        is_exact_camera_oracle=False,
    )
    edge_pt, _ = cam.project_img_to_pitch(np.array([1.0, 0.0]))
    theta = np.deg2rad(35.0)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    aniso_cov = R @ np.diag([144.0, 9.0]) @ R.T

    cases = [
        (edge_pt, np.diag([36.0, 25.0]), edge_pt + np.array([4.0, -2.0])),
        (edge_pt + np.array([-3.0, 2.0]), aniso_cov, edge_pt + np.array([6.0, 3.0])),
    ]
    for mu, cov, y in cases:
        o9 = update_single_gaussian_with_negative_evidence(
            mu, cov, est, NegativeEvidenceConfig(p_det=0.92, strength=1.0, quadrature_order=9, hdr_grid_n=25), y_eval=y, compute_hdr=True
        )
        o13 = update_single_gaussian_with_negative_evidence(
            mu, cov, est, NegativeEvidenceConfig(p_det=0.92, strength=1.0, quadrature_order=13, hdr_grid_n=41), y_eval=y, compute_hdr=True
        )
        o17 = update_single_gaussian_with_negative_evidence(
            mu, cov, est, NegativeEvidenceConfig(p_det=0.92, strength=1.0, quadrature_order=17, hdr_grid_n=61), y_eval=y, compute_hdr=True
        )
        # 13x13 must be strictly closer to 17x17 than 9x9 on Z_t, NLL, and Energy Score
        assert abs(o13["Z_t"] - o17["Z_t"]) < abs(o9["Z_t"] - o17["Z_t"])
        assert abs(o13["Z_t"] - o17["Z_t"]) < 0.015
        assert abs(o9["Z_t"] - o17["Z_t"]) < 0.04
        assert np.linalg.norm(o13["mean_xy"] - o17["mean_xy"]) < np.linalg.norm(o9["mean_xy"] - o17["mean_xy"]) + 0.02
        assert np.linalg.norm(o13["mean_xy"] - o17["mean_xy"]) < 0.12
        assert abs(o13["nll_exact_nats"] - o17["nll_exact_nats"]) < abs(o9["nll_exact_nats"] - o17["nll_exact_nats"])
        assert abs(o13["nll_exact_nats"] - o17["nll_exact_nats"]) < 0.035
        assert abs(o13["energy_score_m"] - o17["energy_score_m"]) < abs(o9["energy_score_m"] - o17["energy_score_m"])
        assert abs(o13["energy_score_m"] - o17["energy_score_m"]) < 0.12
        assert abs(o9["hdr_area_m2"]["90"] - o17["hdr_area_m2"]["90"]) / max(o17["hdr_area_m2"]["90"], 1.0) < 0.08
