"""Week 3 deterministic evaluation integrity, period-key isolation, calibration, and leakage tests."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.contract import CausalProvenance, PredictionRecord
from baselines.kinematic import B4Config, B4_METHOD_ID, run_b4_ou_kalman_fov_complement
from evaluation.data_loader import PeriodTrackingData
from evaluation.week2_benchmark import PreparedMatch, _tune_on_train_matches, run_split_protocol
from evaluation.week2_metrics import (
    compute_paired_match_comparisons,
    evaluate_predictions_for_match,
    validate_metric_denominators,
)
from visibility.policies import CameraFrameState, DEFAULT_CAMERA_POLICIES, simulate_camera_trajectory
from visibility.visibility_sim import DetectorDropoutConfig, VIS_CAMERA_EXCLUDED, VIS_VISIBLE_DETECTED


def _make_static_cam(frame_id: int, ts: float, poly: np.ndarray) -> CameraFrameState:
    return CameraFrameState(
        frame_id=frame_id,
        timestamp_s=ts,
        policy_id="synthetic_test",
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


# ---- Phase 1 Release Gate: Two-Period Reused Frame/Entity Key Isolation ----

def test_two_period_reused_frame_and_entity_keys_never_collide_or_join_episodes():
    """Synthetic two-period match reusing identical frame_ids, timestamps, and entity_id across periods.

    Verifies:
    - Each period uses its own ground truth `(period, frame_id, entity_id)`.
    - Each period uses its own camera polygon `(period, frame_id)` (both Gaussian and B4 KDE cache).
    - Episode FDE and step-speed metrics group strictly by `(period, entity_id)` without joining periods.
    """
    poly_p1 = np.array([[55.0, 0.0], [105.0, 0.0], [105.0, 68.0], [55.0, 68.0]], dtype=np.float64)  # right half visible
    poly_p2 = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 68.0], [0.0, 68.0]], dtype=np.float64)  # left half visible

    records: list[PredictionRecord] = []
    gt_lookup: dict[tuple[int, int, str], np.ndarray] = {}
    cam_lookup: dict[tuple[int, int], CameraFrameState] = {}

    # Both periods reuse frame_id = 0..4, timestamp_s = 0.0..0.8, entity_id = "E1"
    for fid in range(5):
        ts = fid * 0.2
        cam_lookup[(1, fid)] = _make_static_cam(fid, ts, poly_p1)
        cam_lookup[(2, fid)] = _make_static_cam(fid, ts, poly_p2)

        # Period 1: player offscreen on LEFT (x=10), predicted at x=10 (exact error 0.0 m, speed 0 m/s)
        gt_lookup[(1, fid, "E1")] = np.array([10.0, 34.0], dtype=np.float64)
        records.append(
            PredictionRecord(
                match_id="SYN", period=1, frame_id=fid, timestamp_s=ts, entity_id="E1",
                horizon_s=0.4 + ts, evidence_age_s=0.4 + ts, visibility_category=VIS_CAMERA_EXCLUDED,
                method_id="B3_ou_kalman", config_id="test", abstained=False,
                mean_xy=np.array([10.0, 34.0], dtype=np.float64),
                cov_xy=np.diag([4.0, 4.0]),
                samples_xy=None, sample_weights=None,
                provenance=CausalProvenance(1, 0, 0, 0.0),
                distribution_type="gaussian",
            )
        )

        # Period 2: same entity offscreen on RIGHT (x=90), predicted at x=88 (exact error 2.0 m, speed 0 m/s)
        gt_lookup[(2, fid, "E1")] = np.array([90.0, 34.0], dtype=np.float64)
        records.append(
            PredictionRecord(
                match_id="SYN", period=2, frame_id=fid, timestamp_s=ts, entity_id="E1",
                horizon_s=0.4 + ts, evidence_age_s=0.4 + ts, visibility_category=VIS_CAMERA_EXCLUDED,
                method_id="B3_ou_kalman", config_id="test", abstained=False,
                mean_xy=np.array([88.0, 34.0], dtype=np.float64),
                cov_xy=np.diag([4.0, 4.0]),
                samples_xy=None, sample_weights=None,
                provenance=CausalProvenance(1, 0, 0, 0.0),
                distribution_type="gaussian",
            )
        )

    res = evaluate_predictions_for_match(records, gt_lookup, cam_lookup, max_age_s=10.0)[VIS_CAMERA_EXCLUDED]
    # Mean of 5 x 0.0 m (P1) and 5 x 2.0 m (P2) = 1.0 m exactly (would fail if P2 overwrote P1 GT!)
    assert res["mde_m"] == pytest.approx(1.0, abs=1e-4)
    # Two separate episodes (one per period) -> FDE = mean(0.0, 2.0) = 1.0 m, denominator == 2
    assert res["metric_denominators"]["fde_m"] == 2
    assert res["fde_m"] == pytest.approx(1.0, abs=1e-4)
    # Within each period, prediction is stationary (0 m/s). Interleaving P1 & P2 would yield ~390 m/s!
    assert res["metric_denominators"]["step_speed_gt_12mps_rate"] == 8  # 4 transitions per period
    assert res["step_speed_gt_12mps_rate"] == pytest.approx(0.0)
    # Each period's point lies outside its OWN camera polygon (P1 x=10 outside [55,105]; P2 x=88 outside [0,50])
    assert res["point_fov_violation_rate"] == pytest.approx(0.0)

    # Also verify B4 particle KDE cache isolates Period 1 and Period 2 for identical (frame_id, margin)
    rng = np.random.default_rng(7)
    part_records = []
    for rec in records:
        center = rec.mean_xy
        assert center is not None
        samps = rng.normal(loc=center, scale=0.5, size=(64, 2))
        part_records.append(
            PredictionRecord(
                **{
                    **rec.__dict__,
                    "method_id": B4_METHOD_ID,
                    "samples_xy": samps,
                    "sample_weights": np.full(64, 1.0 / 64.0),
                    "uses_oracle_visibility_category": True,
                    "distribution_type": "weighted_particles",
                    "support_margin_m": 5.0,
                }
            )
        )
    res_p = evaluate_predictions_for_match(
        part_records, gt_lookup, cam_lookup, max_age_s=10.0, kde_selection_method="full"
    )[VIS_CAMERA_EXCLUDED]
    assert res_p["sample_fov_violation_rate"] == pytest.approx(0.0)
    assert res_p["kde_subsampling"]["eligible_particle_predictions"] == 10
    assert res_p["kde_subsampling"]["scored_by_kde_hdr"] == 10
    assert res_p["hdr_construction"] == "numerical_kde_grid_on_support_complement"


# ---- Phase 2: Calibration, Subsampling Telemetry & Denominator Reconciliation ----

def test_calibration_signed_abs_errors_age_bands_and_kde_subsampling_modes():
    """Verify 50/80/90/95% signed/abs calibration, age-band stratification, and KDE subsampling metadata."""
    poly = np.array([[55.0, 0.0], [105.0, 0.0], [105.0, 68.0], [55.0, 68.0]], dtype=np.float64)
    cam_lookup = {(1, fid): _make_static_cam(fid, fid * 0.5, poly) for fid in range(12)}
    gt_lookup = {(1, fid, "E1"): np.array([20.0, 34.0], dtype=np.float64) for fid in range(12)}
    rng = np.random.default_rng(42)

    recs = []
    for fid in range(12):
        age = 0.5 + fid * 0.5  # spans (0,1]s, (1,3]s, (3,5]s, (5,10]s
        samps = rng.normal(loc=[20.0, 34.0], scale=2.0, size=(64, 2))
        recs.append(
            PredictionRecord(
                match_id="SYN", period=1, frame_id=fid, timestamp_s=fid * 0.5, entity_id="E1",
                horizon_s=age, evidence_age_s=age, visibility_category=VIS_CAMERA_EXCLUDED,
                method_id=B4_METHOD_ID, config_id="test", abstained=False,
                mean_xy=np.mean(samps, axis=0), cov_xy=np.cov(samps.T),
                samples_xy=samps, sample_weights=np.full(64, 1.0 / 64.0),
                provenance=CausalProvenance(1, 0, 0, 0.0),
                uses_oracle_visibility_category=True,
                distribution_type="weighted_particles",
                support_margin_m=5.0,
            )
        )

    r_sys = evaluate_predictions_for_match(
        recs, gt_lookup, cam_lookup, max_age_s=10.0, kde_stride=3, kde_selection_method="systematic_stride"
    )[VIS_CAMERA_EXCLUDED]
    assert r_sys["kde_subsampling"]["eligible_particle_predictions"] == 12
    assert r_sys["kde_subsampling"]["scored_by_kde_hdr"] == 4
    assert r_sys["kde_subsampling"]["subsampling_stride"] == 3
    assert r_sys["kde_subsampling"]["selection_method"] == "systematic_stride"
    assert r_sys["metric_denominators"]["kde_nll_in_support_nats"] == 4
    assert r_sys["metric_denominators"]["mde_m"] == 12
    for lvl in ("50", "80", "90", "95"):
        emp = r_sys["hdr_coverage"][lvl]
        nom = float(lvl) / 100.0
        assert r_sys["hdr_signed_error"][lvl] == pytest.approx(emp - nom, abs=1e-4)
        assert r_sys["hdr_abs_error"][lvl] == pytest.approx(abs(emp - nom), abs=1e-4)
    assert "(0,1]s" in r_sys["calibration_by_age_band"]
    assert "(1,3]s" in r_sys["calibration_by_age_band"]
    assert "(3,5]s" in r_sys["calibration_by_age_band"]
    assert "(5,10]s" in r_sys["calibration_by_age_band"]

    r_rnd = evaluate_predictions_for_match(
        recs, gt_lookup, cam_lookup, max_age_s=10.0, kde_stride=3, kde_selection_method="seeded_random", kde_selection_seed=123
    )[VIS_CAMERA_EXCLUDED]
    assert r_rnd["kde_subsampling"]["selection_method"] == "seeded_random"
    assert r_rnd["kde_subsampling"]["selection_seed"] == 123
    assert r_rnd["kde_subsampling"]["scored_by_kde_hdr"] == 4


def test_denominator_reconciliation_validator_fails_on_every_mismatch():
    """Ensure validate_metric_denominators catches any coverage or denominator inconsistency."""
    valid_base = {
        "total_eligible_targets": 20,
        "cold_start_targets": 2,
        "within_age_window_targets": 12,
        "exceeds_age_window_targets": 6,
        "predicted_targets_within_age_window": 11,
        "explicitly_abstained_within_age_window": 1,
        "predicted_targets_all_eligible": 17,
        "explicitly_abstained_all_eligible": 3,
        "infeasible_abstained_targets": 1,
        "metric_denominators": {"mde_m": 11, "energy_score_m": 11},
        "kde_subsampling": {"eligible_particle_predictions": 11, "scored_by_kde_hdr": 5},
    }
    validate_metric_denominators(valid_base)  # must pass

    bad1 = {**valid_base, "exceeds_age_window_targets": 5}
    with pytest.raises(ValueError, match="Target partition mismatch"):
        validate_metric_denominators(bad1)

    bad2 = {**valid_base, "explicitly_abstained_within_age_window": 0}
    with pytest.raises(ValueError, match="Age-window prediction partition mismatch"):
        validate_metric_denominators(bad2)

    bad3 = {**valid_base, "explicitly_abstained_all_eligible": 2}
    with pytest.raises(ValueError, match="All-eligible prediction partition mismatch"):
        validate_metric_denominators(bad3)

    bad4 = {**valid_base, "metric_denominators": {"mde_m": 10, "energy_score_m": 11}}
    with pytest.raises(ValueError, match="MDE denominator"):
        validate_metric_denominators(bad4)

    bad5 = {**valid_base, "kde_subsampling": {"eligible_particle_predictions": 5, "scored_by_kde_hdr": 6}}
    with pytest.raises(ValueError, match="KDE scored"):
        validate_metric_denominators(bad5)


# ---- Phase 4: Automated Train/Test Leakage Spy & Cache-Identity Tests ----

def _make_tiny_prepared_match(dataset: str, match_id: str, seed: int, policy_id: str = "medium_broadcast") -> PreparedMatch:
    """Create a tiny 2-period synthetic match (30 steps @ 5 Hz per period) for fast split-protocol spy tests."""
    n_full = 150  # 6 seconds @ 25 Hz
    fids_full = np.arange(n_full, dtype=np.int64)
    ts_full = fids_full * 0.04
    sample_idx = np.arange(0, n_full, 5, dtype=np.int64)  # 30 steps @ 5 Hz
    periods = []
    for p_num in (1, 2):
        # Ball sweeps right so left-side player exits FOV cleanly after t=1.6s
        bx = 30.0 + 10.0 * ts_full
        by = np.full(n_full, 34.0, dtype=np.float64)
        pos = np.zeros((len(sample_idx), 2, 2), dtype=np.float64)
        # Player 0 starts visible near x=25 then drifts left offscreen; Player 1 stays near ball
        pos[:, 0, 0] = 28.0 - 2.0 * ts_full[sample_idx]
        pos[:, 0, 1] = 34.0
        pos[:, 1, 0] = bx[sample_idx]
        pos[:, 1, 1] = 34.0
        periods.append(
            PeriodTrackingData(
                dataset=dataset,
                match_id=match_id,
                period=p_num,
                pitch_length_m=105.0,
                pitch_width_m=68.0,
                source_fps=25.0,
                inference_fps=5.0,
                ball_frame_ids_full=fids_full + (p_num - 1) * 1000,
                ball_timestamps_full=ts_full,
                ball_xy_full=np.column_stack([bx, by]),
                ball_observed_full=np.ones(n_full, dtype=bool),
                sample_indices_in_full=sample_idx,
                frame_ids=fids_full[sample_idx] + (p_num - 1) * 1000,
                timestamps_s=ts_full[sample_idx],
                entity_ids=[f"{dataset}:{match_id}:p0", f"{dataset}:{match_id}:p1"],
                entity_types=["player", "player"],
                team_ids=["home", "away"],
                roles=["", ""],
                positions_xy=pos,
                gt_available=np.ones((len(sample_idx), 2), dtype=bool),
            )
        )
    return PreparedMatch(dataset, match_id, periods, policy_id, DetectorDropoutConfig(miss_rate=0.05, seed=seed), seed)


def test_split_protocol_train_test_leakage_spy_and_cache_identity():
    """Spy on run_split_protocol across full 7 DFL (5 Fortuna + 2 non-Fortuna) + 3 Metrica split structure."""
    fortuna_ids = [f"F{i}" for i in range(1, 6)]
    non_fortuna_ids = ["NF1", "NF2"]
    dfl_ids = sorted(fortuna_ids + non_fortuna_ids)
    metrica_ids = ["M1", "M2", "M3"]

    dfl_prep = {mid: _make_tiny_prepared_match("dfl_idsse", mid, seed=100 + idx) for idx, mid in enumerate(dfl_ids)}
    met_prep = {mid: _make_tiny_prepared_match("metrica", mid, seed=200 + idx) for idx, mid in enumerate(metrica_ids)}

    cfg = {
        "seed": 42,
        "horizons_s": [0.4, 1.0, 2.0],
        "horizon_tolerance_s": 0.2,
        "max_offscreen_age_s": 10.0,
        "b4_particles": 64,
        "b4_support_margin_m": 5.0,
        "fortuna_dusseldorf_matches": fortuna_ids,
        "non_fortuna_dfl_matches": non_fortuna_ids,
        "metrica_zero_shot_matches": metrica_ids,
        "tuning_grid": {
            "b1_diffusivity_m2ps": [3.0],
            "b2_window_s": [0.6],
            "b2_damping_gamma": [0.35],
            "b2_q_pos": [0.6],
            "b3_theta": [0.35],
            "b3_sigma_a": [2.0],
            "b3_sigma_meas": [0.25],
        },
    }

    spy_calls: list[tuple[str, list[str], list[str]]] = []

    def _spy(split_label: str, train_mids: list[str], train_ds: list[str]) -> None:
        spy_calls.append((split_label, list(train_mids), list(train_ds)))

    out = run_split_protocol(dfl_prep, met_prep, cfg, eval_stride=1, on_tune_call=_spy)

    # Exactly 7 LOMO folds + 2 Fortuna grouped directions = 9 tuning calls; ZERO tuning calls on Metrica!
    assert len(spy_calls) == 9
    lomo_calls = [c for c in spy_calls if c[0].startswith("dfl_lomo_test=")]
    assert len(lomo_calls) == 7
    for label, train_mids, train_ds in lomo_calls:
        test_mid = label.split("=")[1]
        assert test_mid not in train_mids, f"LEAKAGE: test match {test_mid} appeared in LOMO training set!"
        assert set(train_mids) == set(dfl_ids) - {test_mid}
        assert set(train_ds) == {"dfl_idsse"}
        assert not (set(train_mids) & set(metrica_ids)), "LEAKAGE: Metrica match entered DFL LOMO tuning!"

    f_a = [c for c in spy_calls if c[0] == "fortuna_train_non_fortuna_test_fortuna"][0]
    assert set(f_a[1]) == set(non_fortuna_ids)
    assert not (set(f_a[1]) & set(fortuna_ids))

    f_b = [c for c in spy_calls if c[0] == "fortuna_train_fortuna_test_non_fortuna"][0]
    assert set(f_b[1]) == set(fortuna_ids)
    assert not (set(f_b[1]) & set(non_fortuna_ids))

    # Verify paired comparisons populated cleanly
    assert "B2_vs_B3" in out["dfl_lomo_paired_comparisons"]
    assert "B2_vs_B4_oracle" in out["metrica_zero_shot_paired_comparisons"]

    # Verify score_cache key separates policy_id and seed so distinct configs never collide
    pm_tight = _make_tiny_prepared_match("dfl_idsse", "NF1", seed=101, policy_id="tight_follow")
    pm_wide = _make_tiny_prepared_match("dfl_idsse", "NF1", seed=101, policy_id="wide_tactical")
    cache: dict[tuple[object, ...], float | None] = {}
    _tune_on_train_matches([pm_tight], cfg, score_cache=cache)
    n_after_tight = len(cache)
    _tune_on_train_matches([pm_wide], cfg, score_cache=cache)
    assert len(cache) == n_after_tight * 2, "Cache keys collided across distinct camera policies!"


# ---- Phase 5: Paired Match-Level Comparison Sanity ----

def test_paired_match_comparisons_exact_diffs_and_exploratory_flag():
    mids = ["M1", "M2", "M3"]
    reps_a = [
        {VIS_CAMERA_EXCLUDED: {"mde_m": 4.0, "fde_m": 6.0, "energy_score_m": 3.0, "by_horizon": {"8.0": {"mde_m": 8.0}}, "hdr_abs_error": {"90": 0.02}, "hdr_area_m2": {"90": 350.0}}},
        {VIS_CAMERA_EXCLUDED: {"mde_m": 4.5, "fde_m": 6.5, "energy_score_m": 3.5, "by_horizon": {"8.0": {"mde_m": 8.5}}, "hdr_abs_error": {"90": 0.04}, "hdr_area_m2": {"90": 360.0}}},
        {VIS_CAMERA_EXCLUDED: {"mde_m": 5.0, "fde_m": 7.0, "energy_score_m": 4.0, "by_horizon": {"8.0": {"mde_m": 9.0}}, "hdr_abs_error": {"90": 0.03}, "hdr_area_m2": {"90": 370.0}}},
    ]
    reps_b = [
        {VIS_CAMERA_EXCLUDED: {"mde_m": 4.2, "fde_m": 6.2, "energy_score_m": 3.3, "by_horizon": {"8.0": {"mde_m": 7.8}}, "hdr_abs_error": {"90": 0.08}, "hdr_area_m2": {"90": 800.0}}},
        {VIS_CAMERA_EXCLUDED: {"mde_m": 4.7, "fde_m": 6.7, "energy_score_m": 3.8, "by_horizon": {"8.0": {"mde_m": 8.3}}, "hdr_abs_error": {"90": 0.09}, "hdr_area_m2": {"90": 820.0}}},
        {VIS_CAMERA_EXCLUDED: {"mde_m": 5.2, "fde_m": 7.2, "energy_score_m": 4.3, "by_horizon": {"8.0": {"mde_m": 8.8}}, "hdr_abs_error": {"90": 0.07}, "hdr_area_m2": {"90": 840.0}}},
    ]
    comp = compute_paired_match_comparisons(mids, reps_a, reps_b, method_a="B2", method_b="B3")
    mde_c = comp["metrics"]["mde_m"]
    assert mde_c["mean_diff"] == pytest.approx(-0.2)
    assert mde_c["n_a_better"] == 3 and mde_c["n_b_better"] == 0 and mde_c["n_tied"] == 0
    assert mde_c["exploratory_only"] is True
    mde8_c = comp["metrics"]["mde_8s_m"]
    assert mde8_c["mean_diff"] == pytest.approx(0.2)
    assert mde8_c["n_a_better"] == 0 and mde8_c["n_b_better"] == 3


# ---- Phase 2C: Ordered Particle Cloud Tail-Truncation Regression Gate ----

def test_particle_energy_score_and_kde_do_not_truncate_ordered_tail():
    """Systematic resampling preserves mixture ordering; subsampling must span [0, m-1] without tail loss."""
    from evaluation.week2_metrics import energy_score_from_samples, particle_kde_nll_and_hdr

    rng = np.random.default_rng(7)
    # Construct an ordered 256-particle cloud: first 240 near (15, 34), last 16 (6.25% tail) near (90, 34)
    core = rng.normal(loc=(15.0, 34.0), scale=1.5, size=(240, 2))
    tail = rng.normal(loc=(90.0, 34.0), scale=1.5, size=(16, 2))
    ordered_samples = np.vstack([core, tail])
    y = np.array([15.0, 34.0], dtype=np.float64)

    es_full = energy_score_from_samples(y, ordered_samples, pairwise_cap=256)
    es_cap64 = energy_score_from_samples(y, ordered_samples, pairwise_cap=64)
    es_cap48 = energy_score_from_samples(y, ordered_samples, pairwise_cap=48)

    # Under the old `samples[::m//cap][:cap]` bug, cap=48 dropped indices 240..255 completely (> 2.5 m error!).
    # With evenly spaced `np.linspace(0, m-1, k, dtype=int)`, cap=64 and cap=48 closely track exact cap=256.
    assert abs(es_cap64 - es_full) < 0.25, f"cap=64 drifted from exact cap=256: {es_cap64} vs {es_full}"
    assert abs(es_cap48 - es_full) < 0.35, f"cap=48 drifted from exact cap=256: {es_cap48} vs {es_full}"

    # Also verify KDE evaluates non-negligible density at the tail mode (would collapse to floor if tail dropped!)
    fov = np.array([[45.0, 20.0], [60.0, 20.0], [60.0, 48.0], [45.0, 48.0]], dtype=np.float64)
    y_tail = np.array([90.0, 34.0], dtype=np.float64)
    nll_tail_64, _, _, in_sup = particle_kde_nll_and_hdr(y_tail, ordered_samples, fov, particle_cap=64)
    nll_tail_256, _, _, _ = particle_kde_nll_and_hdr(y_tail, ordered_samples, fov, particle_cap=256)
    assert in_sup is True and nll_tail_64 is not None and nll_tail_256 is not None
    assert abs(nll_tail_64 - nll_tail_256) < 0.4, f"KDE tail NLL drifted: {nll_tail_64} vs {nll_tail_256}"

