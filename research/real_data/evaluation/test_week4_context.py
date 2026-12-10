"""Week 4 deterministic unit, causality, leakage, fallback, and period-isolation tests for B5 context estimators."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.context import (
    B5Config,
    B5_BALL_METHOD_ID,
    B5_COMBINED_METHOD_ID,
    B5_TEAM_METHOD_ID,
    run_b5_context_aware,
)
from baselines.kinematic import B2Config, run_b2_windowed_damped_cv
from visibility.policies import CameraFrameState
from visibility.visibility_sim import (
    DetectorDropoutConfig,
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
    VIS_UNKNOWN,
    VIS_VISIBLE_DETECTED,
    simulate_ball_observations,
    simulate_visibility_labels,
)


def _make_cam(frame_id: int, ts: float, poly: np.ndarray) -> CameraFrameState:
    return CameraFrameState(
        frame_id=frame_id,
        timestamp_s=ts,
        policy_id="synthetic_w4",
        seed=1,
        aim_x_m=52.5,
        aim_y_m=34.0,
        hfov_deg=42.0,
        ball_input_x_m=52.5,
        ball_input_y_m=34.0,
        homography_pitch_to_img=np.eye(3, dtype=np.float64),
        visible_polygon_pitch=poly,
        unclipped_polygon_pitch=poly,
        visible_area_m2=1000.0,
        pitch_length_m=105.0,
        pitch_width_m=68.0,
    )


def _make_synthetic_team_shift_scene(t_len: int = 50):
    """Build a synthetic 5 Hz sequence where a 4-player team shifts +20 m upfield while player 0 is off-screen."""
    frame_ids = np.arange(t_len, dtype=np.int64)
    ts = frame_ids * 0.2  # 0.0 .. 9.8 s
    entity_ids = ["T1_P0", "T1_P1", "T1_P2", "T1_P3", "T2_P0"]
    team_ids = ["HOME", "HOME", "HOME", "HOME", "AWAY"]
    # Initial formation offsets relative to team anchor
    base_offsets = np.array(
        [
            [20.0, 20.0],  # T1_P0 (target: goes offscreen at t >= 15)
            [35.0, 25.0],  # T1_P1 (teammate stays visible)
            [38.0, 42.0],  # T1_P2 (teammate stays visible)
            [32.0, 34.0],  # T1_P3 (teammate stays visible)
            [60.0, 34.0],  # T2_P0 (opponent)
        ],
        dtype=np.float64,
    )
    gt_xy = np.zeros((t_len, 5, 2), dtype=np.float64)
    ball_gt = np.zeros((t_len, 2), dtype=np.float64)
    for t in range(t_len):
        # Stationary for first 15 frames (3.0 s) so B2 exit velocity is ~0, then entire team shifts +20 m in x!
        shift_x = 0.0 if t < 15 else 20.0 * ((t - 14) / float(t_len - 15))
        gt_xy[t] = base_offsets + np.array([shift_x, 0.0])
        ball_gt[t] = np.array([40.0 + 1.5 * shift_x, 34.0], dtype=np.float64)

    obs_xy = gt_xy.copy()
    cats = np.full((t_len, 5), VIS_VISIBLE_DETECTED, dtype=object)
    # Hide T1_P0 for t >= 15 (camera-excluded)
    obs_xy[15:, 0, :] = np.nan
    cats[15:, 0] = VIS_CAMERA_EXCLUDED
    return frame_ids, ts, entity_ids, team_ids, gt_xy, obs_xy, cats, ball_gt


def test_b5_strict_causality_future_player_and_ball_mutations_never_alter_past():
    """Mutating future player or ball observations after t_cut must leave all predictions at <= t_cut identical."""
    fids, ts, eids, tids, _, obs_xy, cats, ball_obs = _make_synthetic_team_shift_scene(t_len=45)
    t_cut = 28

    obs_mut = obs_xy.copy()
    obs_mut[t_cut + 1 :, 1:, :] += 45.0  # drastic future teammate shift
    ball_mut = ball_obs.copy()
    ball_mut[t_cut + 1 :, :] -= 50.0  # drastic future ball shift

    cfg = B5Config(use_team_context=True, use_ball_context=True, method_id=B5_COMBINED_METHOD_ID)
    recs_a = run_b5_context_aware(
        match_id="SYN", period=1, frame_ids=fids, timestamps_s=ts, entity_ids=eids, team_ids=tids,
        obs_xy=obs_xy, visibility_categories=cats, ball_obs_xy=ball_obs, cfg=cfg,
    )
    recs_b = run_b5_context_aware(
        match_id="SYN", period=1, frame_ids=fids, timestamps_s=ts, entity_ids=eids, team_ids=tids,
        obs_xy=obs_mut, visibility_categories=cats, ball_obs_xy=ball_mut, cfg=cfg,
    )
    checked = 0
    for ra, rb in zip(recs_a, recs_b):
        ra.validate()
        assert ra.uses_oracle_visibility_category is False
        if ra.frame_id <= t_cut:
            checked += 1
            assert ra.abstained == rb.abstained
            if not ra.abstained:
                np.testing.assert_allclose(ra.mean_xy, rb.mean_xy, atol=1e-12)
                np.testing.assert_allclose(ra.cov_xy, rb.cov_xy, atol=1e-12)
    assert checked > 0


def test_invisible_ball_never_leaks_and_player_visibility_unchanged():
    """simulate_ball_observations must strictly mask off-FOV/dropped/missing ball and never alter player visibility."""
    poly = np.array([[20.0, 10.0], [70.0, 10.0], [70.0, 58.0], [20.0, 58.0]], dtype=np.float64)
    cams = [_make_cam(t, t * 0.2, poly) for t in range(10)]
    ball_a = np.array(
        [
            [40.0, 34.0],  # inside FOV
            [5.0, 34.0],   # OUTSIDE FOV (left)
            [95.0, 34.0],  # OUTSIDE FOV (right)
            [50.0, 34.0],  # inside FOV
            [50.0, 34.0],  # unavailable GT
            [45.0, 34.0],  # inside FOV
            [10.0, 5.0],   # OUTSIDE FOV
            [45.0, 34.0],  # inside FOV
            [45.0, 34.0],  # inside FOV
            [99.0, 65.0],  # OUTSIDE FOV
        ],
        dtype=np.float64,
    )
    ball_b = ball_a.copy()
    # Wildly change invisible off-FOV ball coordinates (frames 1, 2, 6, 9) and unavailable frame 4
    for idx in (1, 2, 4, 6, 9):
        ball_b[idx] = np.array([1.0 + idx, 1.0], dtype=np.float64)
    avail = np.array([True, True, True, True, False, True, True, True, True, True], dtype=bool)

    cats_a, bobs_a = simulate_ball_observations(ball_a, avail, cams, dropout_cfg=DetectorDropoutConfig(miss_rate=0.0))
    cats_b, bobs_b = simulate_ball_observations(ball_b, avail, cams, dropout_cfg=DetectorDropoutConfig(miss_rate=0.0))

    assert list(cats_a) == list(cats_b)
    for idx in (1, 2, 6, 9):
        assert cats_a[idx] == VIS_CAMERA_EXCLUDED
        assert np.all(np.isnan(bobs_a[idx]))
        assert np.all(np.isnan(bobs_b[idx]))
    assert cats_a[4] == VIS_UNKNOWN and np.all(np.isnan(bobs_a[4]))
    for idx in (0, 3, 5, 7, 8):
        assert cats_a[idx] == VIS_VISIBLE_DETECTED
        np.testing.assert_allclose(bobs_a[idx], ball_a[idx])

    # Verify independent dropout drops some in-FOV balls deterministically without altering simulate_visibility_labels
    pos_players = np.tile(np.array([[40.0, 34.0], [5.0, 34.0]]), (10, 1, 1))
    p_avail = np.ones((10, 2), dtype=bool)
    p_cats1, p_obs1 = simulate_visibility_labels(pos_players, p_avail, cams, dropout_cfg=DetectorDropoutConfig(miss_rate=0.05, seed=202603))
    _, bobs_drop = simulate_ball_observations(ball_a, avail, cams, dropout_cfg=DetectorDropoutConfig(miss_rate=0.5, seed=202603 + 777))
    p_cats2, p_obs2 = simulate_visibility_labels(pos_players, p_avail, cams, dropout_cfg=DetectorDropoutConfig(miss_rate=0.05, seed=202603))
    assert np.array_equal(p_cats1, p_cats2)
    np.testing.assert_allclose(np.nan_to_num(p_obs1), np.nan_to_num(p_obs2))
    # Off-FOV ball frames remain NaN under dropout too
    for idx in (1, 2, 4, 6, 9):
        assert np.all(np.isnan(bobs_drop[idx]))


def test_b5_hidden_gt_and_visibility_labels_never_leak_into_inference():
    """B5 consumes only finite obs_xy/ball_obs_xy; swapping visibility category labels never alters predictions."""
    fids, ts, eids, tids, _, obs_xy, cats, ball_obs = _make_synthetic_team_shift_scene(t_len=35)
    cats_swapped = cats.copy()
    cats_swapped[cats == VIS_CAMERA_EXCLUDED] = VIS_IN_FOV_DETECTOR_MISS

    cfg = B5Config(use_team_context=True, use_ball_context=True, method_id=B5_COMBINED_METHOD_ID)
    recs_off = run_b5_context_aware(
        match_id="SYN", period=1, frame_ids=fids, timestamps_s=ts, entity_ids=eids, team_ids=tids,
        obs_xy=obs_xy, visibility_categories=cats, ball_obs_xy=ball_obs, cfg=cfg,
    )
    recs_miss = run_b5_context_aware(
        match_id="SYN", period=1, frame_ids=fids, timestamps_s=ts, entity_ids=eids, team_ids=tids,
        obs_xy=obs_xy, visibility_categories=cats_swapped, ball_obs_xy=ball_obs, cfg=cfg,
    )
    for r1, r2 in zip(recs_off, recs_miss):
        assert r1.uses_oracle_visibility_category is False
        assert r2.uses_oracle_visibility_category is False
        np.testing.assert_allclose(r1.mean_xy, r2.mean_xy, atol=1e-12)
        np.testing.assert_allclose(r1.cov_xy, r2.cov_xy, atol=1e-12)


def test_b5_exact_fallback_to_b2_when_context_missing_or_stale():
    """When teammates < min_teammates and ball is absent/stale, B5 must match B2 bit-for-bit."""
    fids, ts, eids, tids, _, obs_xy, cats, ball_obs = _make_synthetic_team_shift_scene(t_len=35)

    # Case A: No visible teammates (hide T1_P1..P3 when P0 is off-screen) and no ball
    obs_no_tm = obs_xy.copy()
    obs_no_tm[15:, 1:4, :] = np.nan
    b2_cfg = B2Config(window_s=0.6, damping_gamma=0.35, q_pos_m2ps2=0.6)
    b5_cfg = B5Config(b2=b2_cfg, use_team_context=True, use_ball_context=True, min_teammates=2)

    emit_p0 = np.zeros((35, 5), dtype=bool)
    emit_p0[15:, 0] = True
    meta: dict[tuple[int, int, str], dict[str, object]] = {}

    b5_recs = run_b5_context_aware(
        match_id="SYN", period=1, frame_ids=fids, timestamps_s=ts, entity_ids=eids, team_ids=tids,
        obs_xy=obs_no_tm, visibility_categories=cats, ball_obs_xy=None, cfg=b5_cfg,
        emit_mask=emit_p0, context_meta_out=meta,
    )
    b2_recs = run_b2_windowed_damped_cv(
        match_id="SYN", period=1, entity_id="T1_P0", frame_ids=fids, timestamps_s=ts,
        obs_xy=obs_no_tm[:, 0], visibility_categories=cats[:, 0], cfg=b2_cfg, emit_mask=emit_p0[:, 0],
    )
    assert len(b5_recs) == len(b2_recs) == 20
    for r5, r2 in zip(b5_recs, b2_recs):
        np.testing.assert_allclose(r5.mean_xy, r2.mean_xy, atol=1e-12)
        np.testing.assert_allclose(r5.cov_xy, r2.cov_xy, atol=1e-12)
        m_i = meta[(1, r5.frame_id, "T1_P0")]
        assert m_i["team_context_used"] is False
        assert m_i["ball_context_used"] is False

    # Case B: Stale ball (> max_ball_age_s = 1.0 s) triggers exact B2 fallback for B5_ball
    stale_ball = ball_obs.copy()
    stale_ball[15:, :] = np.nan  # last ball obs at t=14 (ts=2.8 s); by t=21 (ts=4.2 s), ball_age=1.4 s > 1.0 s
    b5_ball_cfg = B5Config(b2=b2_cfg, use_team_context=False, use_ball_context=True, max_ball_age_s=1.0, method_id=B5_BALL_METHOD_ID)
    meta_b: dict[tuple[int, int, str], dict[str, object]] = {}
    b5_ball_recs = run_b5_context_aware(
        match_id="SYN", period=1, frame_ids=fids, timestamps_s=ts, entity_ids=eids, team_ids=tids,
        obs_xy=obs_xy, visibility_categories=cats, ball_obs_xy=stale_ball, cfg=b5_ball_cfg,
        emit_mask=emit_p0, context_meta_out=meta_b,
    )
    for r5, r2 in zip(b5_ball_recs, b2_recs):
        if r5.frame_id >= 21:
            assert meta_b[(1, r5.frame_id, "T1_P0")]["ball_context_used"] is False
            np.testing.assert_allclose(r5.mean_xy, r2.mean_xy, atol=1e-12)
            np.testing.assert_allclose(r5.cov_xy, r2.cov_xy, atol=1e-12)


def test_b5_tracks_coordinated_team_shift_better_than_b2_and_disagreement_inflates_variance():
    """On a coordinated +20 m team shift, B5_team must dramatically beat B2; teammate disagreement inflates variance."""
    fids, ts, eids, tids, gt_xy, obs_xy, cats, ball_obs = _make_synthetic_team_shift_scene(t_len=50)
    emit_p0 = np.zeros((50, 5), dtype=bool)
    emit_p0[15:, 0] = True
    b2_cfg = B2Config(window_s=0.6, damping_gamma=0.35, q_pos_m2ps2=0.6)

    b2_recs = run_b2_windowed_damped_cv(
        match_id="SYN", period=1, entity_id="T1_P0", frame_ids=fids, timestamps_s=ts,
        obs_xy=obs_xy[:, 0], visibility_categories=cats[:, 0], cfg=b2_cfg, emit_mask=emit_p0[:, 0],
    )
    b5_recs = run_b5_context_aware(
        match_id="SYN", period=1, frame_ids=fids, timestamps_s=ts, entity_ids=eids, team_ids=tids,
        obs_xy=obs_xy, visibility_categories=cats, ball_obs_xy=ball_obs,
        cfg=B5Config(b2=b2_cfg, use_team_context=True, use_ball_context=False, method_id=B5_TEAM_METHOD_ID),
        emit_mask=emit_p0,
    )
    b2_mde = float(np.mean([np.linalg.norm(r.mean_xy - gt_xy[r.frame_id, 0]) for r in b2_recs]))
    b5_mde = float(np.mean([np.linalg.norm(r.mean_xy - gt_xy[r.frame_id, 0]) for r in b5_recs]))
    b2_end_err = float(np.linalg.norm(b2_recs[-1].mean_xy - gt_xy[49, 0]))
    b5_end_err = float(np.linalg.norm(b5_recs[-1].mean_xy - gt_xy[49, 0]))
    # B2 sits near x=20 while player moves to x=40 (~10.3 m MDE, 20 m end error); B5 follows the shift cleanly!
    assert b5_mde < b2_mde - 3.0, f"Expected B5 ({b5_mde:.2f} m) to beat B2 ({b2_mde:.2f} m) by > 3 m on team shift"
    assert b5_end_err < b2_end_err - 8.0, f"Expected B5 end err ({b5_end_err:.2f} m) to beat B2 ({b2_end_err:.2f} m) by > 8 m"

    # Now make teammates strongly disagree at t >= 15 (T1_P1 moves +20 m, T1_P2 moves -20 m) -> variance must increase!
    obs_disagree = obs_xy.copy()
    obs_disagree[15:, 2, 0] -= 30.0
    b5_dis = run_b5_context_aware(
        match_id="SYN", period=1, frame_ids=fids, timestamps_s=ts, entity_ids=eids, team_ids=tids,
        obs_xy=obs_disagree, visibility_categories=cats, ball_obs_xy=ball_obs,
        cfg=B5Config(b2=b2_cfg, use_team_context=True, use_ball_context=False, method_id=B5_TEAM_METHOD_ID),
        emit_mask=emit_p0,
    )
    # At the final frame (t=49), disagreeing teammates must yield strictly larger x-variance than unanimous teammates
    assert float(b5_dis[-1].cov_xy[0, 0]) > float(b5_recs[-1].cov_xy[0, 0])


def test_b5_period_isolation_never_mixes_period1_and_period2_offsets():
    """Running Period 2 separately must start with fresh pair statistics (never inheriting Period 1's flipped offsets)."""
    fids, ts, eids, tids, _, obs_p1, cats_p1, _ = _make_synthetic_team_shift_scene(t_len=25)
    # Period 2: teams switched ends, so P0 is now to the RIGHT of P1..P3 (+15 m instead of -15 m)
    obs_p2 = obs_p1.copy()
    obs_p2[:, :, 0] = 105.0 - obs_p2[:, :, 0]
    emit_p0 = np.zeros((25, 5), dtype=bool)
    emit_p0[15:, 0] = True

    cfg = B5Config(use_team_context=True, use_ball_context=False, method_id=B5_TEAM_METHOD_ID)
    recs_p1 = run_b5_context_aware(
        match_id="SYN", period=1, frame_ids=fids, timestamps_s=ts, entity_ids=eids, team_ids=tids,
        obs_xy=obs_p1, visibility_categories=cats_p1, cfg=cfg, emit_mask=emit_p0,
    )
    recs_p2 = run_b5_context_aware(
        match_id="SYN", period=2, frame_ids=fids, timestamps_s=ts, entity_ids=eids, team_ids=tids,
        obs_xy=obs_p2, visibility_categories=cats_p1, cfg=cfg, emit_mask=emit_p0,
    )
    # Exact mirror symmetry across x = 52.5 proves zero Period 1 state bled into Period 2!
    for r1, r2 in zip(recs_p1, recs_p2):
        assert r1.period == 1 and r2.period == 2
        assert r1.mean_xy[0] + r2.mean_xy[0] == pytest.approx(105.0, abs=1e-6)
        assert r1.mean_xy[1] == pytest.approx(r2.mean_xy[1], abs=1e-6)


def test_week4_split_protocol_zero_train_test_or_metrica_leakage():
    """Spy on run_week4_split_protocol tuning calls: zero test-match or Metrica leakage across all 9 tuning splits."""
    from evaluation.data_loader import PeriodTrackingData
    from evaluation.week2_benchmark import PreparedMatch
    from evaluation.week4_benchmark import ContextPreparedMatch, run_week4_split_protocol

    def _make_tiny_ctx_match(ds: str, mid: str, seed: int) -> ContextPreparedMatch:
        t_len = 25
        fids = np.arange(t_len, dtype=np.int64)
        ts = fids * 0.2
        ball_xy = np.column_stack([np.linspace(20.0, 85.0, t_len), np.full(t_len, 34.0)])
        ball_obs = np.ones(t_len, dtype=bool)
        pos = np.zeros((t_len, 4, 2), dtype=np.float64)
        pos[:, 0, :] = [10.0, 34.0]
        pos[:, 1, :] = np.column_stack([np.linspace(25.0, 80.0, t_len), np.full(t_len, 28.0)])
        pos[:, 2, :] = np.column_stack([np.linspace(22.0, 77.0, t_len), np.full(t_len, 40.0)])
        pos[:, 3, :] = [95.0, 34.0]
        gt_av = np.ones((t_len, 4), dtype=bool)
        p1 = PeriodTrackingData(
            dataset=ds, match_id=mid, period=1, pitch_length_m=105.0, pitch_width_m=68.0,
            source_fps=5.0, inference_fps=5.0,
            ball_frame_ids_full=fids, ball_timestamps_full=ts, ball_xy_full=ball_xy, ball_observed_full=ball_obs,
            sample_indices_in_full=np.arange(t_len, dtype=np.int64),
            frame_ids=fids, timestamps_s=ts,
            entity_ids=["H1", "H2", "H3", "A1"], entity_types=["player"] * 4,
            team_ids=["HOME", "HOME", "HOME", "AWAY"], roles=[""] * 4,
            positions_xy=pos, gt_available=gt_av,
        )
        base = PreparedMatch(ds, mid, [p1], "tight_follow", DetectorDropoutConfig(miss_rate=0.05, seed=seed), seed)
        return ContextPreparedMatch(base, DetectorDropoutConfig(miss_rate=0.05, seed=seed + 777))

    fortuna_ids = ["F1", "F2", "F3", "F4", "F5"]
    non_fortuna_ids = ["NF1", "NF2"]
    dfl_ids = sorted(fortuna_ids + non_fortuna_ids)
    metrica_ids = ["M1", "M2", "M3"]

    dfl_prep = {m: _make_tiny_ctx_match("dfl_idsse", m, 100 + i) for i, m in enumerate(dfl_ids)}
    met_prep = {m: _make_tiny_ctx_match("metrica", m, 200 + i) for i, m in enumerate(metrica_ids)}

    b2_c = B2Config(window_s=0.6, damping_gamma=0.35, q_pos_m2ps2=0.6)
    dummy_mrep = {
        VIS_CAMERA_EXCLUDED: {
            "mde_m": 5.0, "fde_m": 6.0, "energy_score_m": 4.0,
            "by_horizon": {"8.0": {"mde_m": 8.0}},
            "hdr_abs_error": {"90": 0.05}, "hdr_area_m2": {"90": 400.0},
        }
    }
    locked_dfl = {m: {"B2_windowed_damped_cv": dummy_mrep, "B3_ou_kalman": dummy_mrep, "B4_oracle_conditioned_fov_ablation": dummy_mrep} for m in dfl_ids}
    locked_met = {m: {"B2_windowed_damped_cv": dummy_mrep, "B3_ou_kalman": dummy_mrep, "B4_oracle_conditioned_fov_ablation": dummy_mrep} for m in metrica_ids}

    w2_cfg = {
        "fortuna_dusseldorf_matches": fortuna_ids,
        "non_fortuna_dfl_matches": non_fortuna_ids,
        "metrica_zero_shot_matches": metrica_ids,
        "horizons_s": [0.4, 1.0],
        "horizon_tolerance_s": 0.2,
        "max_offscreen_age_s": 10.0,
    }
    w4_cfg = {
        "b5_team_tuning_grid": {"lambda_team": [1.0], "pair_var_floor_m2": [25.0]},
        "b5_ball_tuning_grid": {"lambda_ball": [0.5], "ball_gain_x": [0.25]},
        "b5_combined_ball_lambda_grid": [0.25],
        "negative_control_seed": 202604,
        "near_ball_diagnostic_threshold_m": 25.0,
    }

    spy_calls: list[tuple[str, list[str], list[str]]] = []

    def _spy(label: str, train_mids: list[str], train_ds: list[str]) -> None:
        spy_calls.append((label, list(train_mids), list(train_ds)))

    out = run_week4_split_protocol(
        dfl_prep, met_prep,
        {m: b2_c for m in dfl_ids}, b2_c,
        locked_dfl, locked_met, w4_cfg, w2_cfg, eval_stride=1, on_tune_call=_spy,
    )
    assert len(spy_calls) == 9  # 7 LOMO + 2 Fortuna grouped; 0 Metrica tuning calls!
    lomo_calls = [c for c in spy_calls if c[0].startswith("w4_dfl_lomo_test=")]
    assert len(lomo_calls) == 7
    for label, train_mids, train_ds in lomo_calls:
        test_mid = label.split("=")[1]
        assert test_mid not in train_mids
        assert set(train_mids) == set(dfl_ids) - {test_mid}
        assert set(train_ds) == {"dfl_idsse"}
        assert not (set(train_mids) & set(metrica_ids))

    f_a = [c for c in spy_calls if c[0] == "w4_fortuna_train_non_fortuna_test_fortuna"][0]
    assert set(f_a[1]) == set(non_fortuna_ids)
    f_b = [c for c in spy_calls if c[0] == "w4_fortuna_train_fortuna_test_non_fortuna"][0]
    assert set(f_b[1]) == set(fortuna_ids)
    assert "B5_team_vs_B2" in out["dfl_lomo_paired_comparisons"]
    assert "B5_team_vs_NC_shuffled_team" in out["metrica_zero_shot_paired_comparisons"]
