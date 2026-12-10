"""Week 3 empirical evaluation integrity, calibration, numerical sensitivity, and age-window audit.

Audits:
1. Phase 1: 10-match period/frame identity & cross-period episode interleaving audit.
2. Phase 2B: B4 KDE/HDR subsampling bias (full stride=1 vs systematic stride=5 vs seeded random).
3. Phase 2C: Energy Score Monte Carlo & particle subsampling sensitivity + seed reproducibility.
4. Phase 3: Age-window sensitivity (5, 10 [primary], 15, 20 s) across all 7 DFL LOMO folds and
   all 3 Metrica zero-shot matches using locked Week 2 parameters (NO retuning), plus robustness
   to support margin (2, 5, 8 m), KDE grid resolution (1.5, 2.5, 4.0 m), and random seeds.
5. Phase 5: Paired per-match comparisons (B2 vs B3, B2 vs B4_oracle, B3 vs B4_oracle) with
   individual match values, direction consistency, and explicitly labeled exploratory bootstrap.

Writes compact JSON summary to Git-ignored `data/external/normalized/week3_outputs/week3_audit_results.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.kinematic import (
    B1Config,
    B2Config,
    B3Config,
    B4Config,
    B4_METHOD_ID,
    run_b0_abstain,
    run_b1_last_observed,
    run_b2_windowed_damped_cv,
    run_b3_ou_kalman,
    run_b4_ou_kalman_fov_complement,
)
from evaluation.week2_benchmark import PreparedMatch, _load_match_periods
from evaluation.week2_metrics import (
    aggregate_match_metrics,
    compute_paired_match_comparisons,
    evaluate_predictions_for_match,
)
from loaders.common_schema import write_json
from visibility.policies import CameraFrameState
from visibility.visibility_sim import (
    DetectorDropoutConfig,
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
)


def _build_entity_timelines(
    prep: PreparedMatch,
    *,
    periods_subset: list[int] | None = None,
) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Build per-(period, entity_id) full 5 Hz timelines for FDE endpoint-censoring classification."""
    timelines: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for pdata in prep.periods:
        if periods_subset is not None and pdata.period not in periods_subset:
            continue
        cats = prep.categories_by_period[pdata.period]
        p_end_ts = float(pdata.timestamps_s[-1])
        for i in range(len(pdata.entity_ids)):
            avail_idx = np.flatnonzero(pdata.gt_available[:, i])
            if len(avail_idx) < 5:
                continue
            s_i, e_i = int(avail_idx[0]), int(avail_idx[-1]) + 1
            timelines[(pdata.period, pdata.entity_ids[i])] = (
                pdata.timestamps_s[s_i:e_i],
                cats[s_i:e_i, i],
                pdata.gt_available[s_i:e_i, i],
                p_end_ts,
            )
    return timelines


def _collect_match_predictions(
    prep: PreparedMatch,
    method: str,
    params: object,
    *,
    eval_stride: int = 2,
    periods_subset: list[int] | None = None,
) -> tuple[list, dict[tuple[int, int, str], np.ndarray], dict[tuple[int, int], CameraFrameState]]:
    """Generate causal predictions ONCE for a match so multiple cutoffs/metric settings reuse them."""
    all_records = []
    gt_lookup: dict[tuple[int, int, str], np.ndarray] = {}
    cam_lookup: dict[tuple[int, int], CameraFrameState] = {}

    for pdata in prep.periods:
        if periods_subset is not None and pdata.period not in periods_subset:
            continue
        cam_sub = prep.camera_states_by_period[pdata.period]
        cats = prep.categories_by_period[pdata.period]
        obs_xy = prep.obs_xy_by_period[pdata.period]
        for cs in cam_sub:
            cam_lookup[(pdata.period, cs.frame_id)] = cs

        for i in range(len(pdata.entity_ids)):
            eid = pdata.entity_ids[i]
            avail_idx = np.flatnonzero(pdata.gt_available[:, i])
            if len(avail_idx) < 5:
                continue
            s_i, e_i = int(avail_idx[0]), int(avail_idx[-1]) + 1
            fids = pdata.frame_ids[s_i:e_i]
            ts = pdata.timestamps_s[s_i:e_i]
            o_xy = obs_xy[s_i:e_i, i]
            v_cats = cats[s_i:e_i, i]
            gt_xy = pdata.positions_xy[s_i:e_i, i]
            gt_av = pdata.gt_available[s_i:e_i, i]
            c_slice = cam_sub[s_i:e_i]

            eval_mask = np.zeros(len(fids), dtype=bool)
            eval_mask[::eval_stride] = True
            eval_mask &= gt_av & ((v_cats == VIS_CAMERA_EXCLUDED) | (v_cats == VIS_IN_FOV_DETECTOR_MISS))
            gt_by_fid = {int(fids[idx]): gt_xy[idx] for idx in np.flatnonzero(eval_mask)}

            if method == "B0_abstain":
                recs = run_b0_abstain(
                    match_id=prep.match_id, period=pdata.period, entity_id=eid,
                    frame_ids=fids, timestamps_s=ts, obs_xy=o_xy, visibility_categories=v_cats,
                )
                recs = [recs[idx] for idx in np.flatnonzero(eval_mask)]
            elif method == "B1_last_observed":
                recs = run_b1_last_observed(
                    match_id=prep.match_id, period=pdata.period, entity_id=eid,
                    frame_ids=fids, timestamps_s=ts, obs_xy=o_xy, visibility_categories=v_cats,
                    cfg=params,  # type: ignore[arg-type]
                    emit_mask=eval_mask,
                )
            elif method == "B2_windowed_damped_cv":
                recs = run_b2_windowed_damped_cv(
                    match_id=prep.match_id, period=pdata.period, entity_id=eid,
                    frame_ids=fids, timestamps_s=ts, obs_xy=o_xy, visibility_categories=v_cats,
                    cfg=params,  # type: ignore[arg-type]
                    emit_mask=eval_mask,
                )
            elif method == "B3_ou_kalman":
                recs = run_b3_ou_kalman(
                    match_id=prep.match_id, period=pdata.period, entity_id=eid,
                    frame_ids=fids, timestamps_s=ts, obs_xy=o_xy, visibility_categories=v_cats,
                    cfg=params,  # type: ignore[arg-type]
                    emit_mask=eval_mask,
                )
            elif method == B4_METHOD_ID:
                recs = run_b4_ou_kalman_fov_complement(
                    match_id=prep.match_id, period=pdata.period, entity_id=eid,
                    frame_ids=fids, timestamps_s=ts, obs_xy=o_xy, visibility_categories=v_cats,
                    camera_states=c_slice,
                    cfg=params,  # type: ignore[arg-type]
                    condition_mask=eval_mask,
                )
                recs = [recs[idx] for idx in np.flatnonzero(eval_mask)]
            else:
                raise ValueError(f"Unknown method: {method}")

            for rec in recs:
                gt_lookup[(pdata.period, rec.frame_id, rec.entity_id)] = gt_by_fid[rec.frame_id]
                all_records.append(rec)

    return all_records, gt_lookup, cam_lookup


def _audit_period_keys(prepared_all: list[PreparedMatch]) -> list[dict[str, object]]:
    """Phase 1 audit: check frame overlap, entity reuse, timestamp reset, and cross-period interleaving."""
    rows = []
    for pm in prepared_all:
        p1, p2 = pm.periods[0], pm.periods[1]
        f1_full, f2_full = set(p1.ball_frame_ids_full.tolist()), set(p2.ball_frame_ids_full.tolist())
        f1_sub, f2_sub = set(p1.frame_ids.tolist()), set(p2.frame_ids.tolist())
        e1, e2 = set(p1.entity_ids), set(p2.entity_ids)
        fe1 = {(int(p1.frame_ids[t]), p1.entity_ids[e]) for t, e in zip(*np.nonzero(p1.gt_available))}
        fe2 = {(int(p2.frame_ids[t]), p2.entity_ids[e]) for t, e in zip(*np.nonzero(p2.gt_available))}
        f_ov_sub = f1_sub & f2_sub
        cam_diff = 0
        if f_ov_sub:
            c1 = {cs.frame_id: cs for cs in pm.camera_states_by_period[1]}
            c2 = {cs.frame_id: cs for cs in pm.camera_states_by_period[2]}
            for fid in f_ov_sub:
                if not np.allclose(c1[fid].visible_polygon_pitch, c2[fid].visible_polygon_pitch):
                    cam_diff += 1

        # Count exact cross-period interleaved transitions under the OLD `by_entity[entity_id]` bug
        interleaved_transitions = 0
        for eid in (e1 & e2):
            i1 = p1.entity_ids.index(eid)
            i2 = p2.entity_ids.index(eid)
            c1_off = pm.categories_by_period[1][::2, i1] == VIS_CAMERA_EXCLUDED
            c2_off = pm.categories_by_period[2][::2, i2] == VIS_CAMERA_EXCLUDED
            ts1 = [(float(p1.timestamps_s[2 * k]), 1) for k in np.flatnonzero(c1_off)]
            ts2 = [(float(p2.timestamps_s[2 * k]), 2) for k in np.flatnonzero(c2_off)]
            merged = sorted(ts1 + ts2, key=lambda pair: pair[0])
            for a, b in zip(merged, merged[1:]):
                if a[1] != b[1] and 0.0 < (b[0] - a[0]) <= 0.5:
                    interleaved_transitions += 1

        rows.append(
            {
                "dataset": pm.dataset,
                "match_id": pm.match_id,
                "p1_frame_range": [int(p1.frame_ids[0]), int(p1.frame_ids[-1])],
                "p2_frame_range": [int(p2.frame_ids[0]), int(p2.frame_ids[-1])],
                "frame_id_overlap_full_25hz": len(f1_full & f2_full),
                "frame_id_overlap_5hz": len(f_ov_sub),
                "frame_entity_overlap_5hz": len(fe1 & fe2),
                "entity_ids_reused_across_periods": len(e1 & e2),
                "total_distinct_entities": len(e1 | e2),
                "p1_timestamp_range_s": [round(float(p1.timestamps_s[0]), 2), round(float(p1.timestamps_s[-1]), 2)],
                "p2_timestamp_range_s": [round(float(p2.timestamps_s[0]), 2), round(float(p2.timestamps_s[-1]), 2)],
                "timestamps_reset_at_period2": bool(float(p2.timestamps_s[0]) < float(p1.timestamps_s[-1])),
                "camera_state_diff_on_overlapping_frames": cam_diff,
                "old_by_entity_cross_period_interleaved_transitions_offscreen": interleaved_transitions,
            }
        )
    return rows


def run_week3_audit(
    config_path: str | Path,
    week2_results_path: str | Path,
    norm_root: str | Path,
    out_dir: str | Path,
) -> dict[str, object]:
    t0 = time.perf_counter()
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    w2 = json.loads(Path(week2_results_path).read_text(encoding="utf-8"))
    norm_path = Path(norm_root)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache_dir = norm_path / "cache_5hz"

    inf_fps = float(cfg["inference_fps"])
    seed = int(cfg["seed"])
    policy_id = str(cfg["primary_camera_policy"])
    drop_cfg = DetectorDropoutConfig(**cfg["detector_dropout"])
    horizons = tuple(cfg["horizons_s"])
    htol = float(cfg["horizon_tolerance_s"])
    b4_particles = int(cfg["b4_particles"])
    b4_margin = float(cfg.get("b4_support_margin_m", 5.0))

    dfl_ids = sorted(cfg["fortuna_dusseldorf_matches"] + cfg["non_fortuna_dfl_matches"])
    metrica_ids = list(cfg["metrica_zero_shot_matches"])

    # Read locked Week 2 per-fold LOMO params & consensus params (NO retuning!)
    locked_lomo_params: dict[str, dict[str, object]] = {}
    for fold in w2["dfl_lomo_folds"]:
        mid = fold["test_match"]
        tp = fold["tuned_params"]
        b3_c = B3Config(**tp["B3_ou_kalman"])
        locked_lomo_params[mid] = {
            "B1_last_observed": B1Config(**tp["B1_last_observed"]),
            "B2_windowed_damped_cv": B2Config(**tp["B2_windowed_damped_cv"]),
            "B3_ou_kalman": b3_c,
            B4_METHOD_ID: B4Config(b3=b3_c, n_particles=b4_particles, pitch_margin_m=b4_margin, seed=seed + 500),
        }
    cp = w2["metrica_zero_shot_consensus_params"]
    cons_b3 = B3Config(**cp["B3_ou_kalman"])
    locked_consensus = {
        "B1_last_observed": B1Config(**cp["B1_last_observed"]),
        "B2_windowed_damped_cv": B2Config(**cp["B2_windowed_damped_cv"]),
        "B3_ou_kalman": cons_b3,
        B4_METHOD_ID: B4Config(b3=cons_b3, n_particles=b4_particles, pitch_margin_m=b4_margin, seed=seed + 500),
    }

    print("[Week3] Loading all 10 matches (7 DFL + 3 Metrica)...", flush=True)
    dfl_prep: dict[str, PreparedMatch] = {}
    for mid in dfl_ids:
        ps = _load_match_periods(norm_path, "dfl_idsse", mid, inf_fps, cache_dir)
        dfl_prep[mid] = PreparedMatch("dfl_idsse", mid, ps, policy_id, drop_cfg, seed)
    met_prep: dict[str, PreparedMatch] = {}
    for mid in metrica_ids:
        ps = _load_match_periods(norm_path, "metrica", mid, inf_fps, cache_dir)
        met_prep[mid] = PreparedMatch("metrica", mid, ps, policy_id, drop_cfg, seed)

    # ---- Phase 1: Period/Frame Identity Audit ----
    print("[Week3] Phase 1: Auditing period/frame/entity key overlaps & episode interleaving...", flush=True)
    phase1_audit = _audit_period_keys([dfl_prep[m] for m in dfl_ids] + [met_prep[m] for m in metrica_ids])

    # ---- Phase 2A + Phase 3 (Age-window sensitivity 5, 10, 15, 20 s) + Phase 5 (Paired diffs) ----
    age_cutoffs = (5.0, 10.0, 15.0, 20.0)
    methods = ("B0_abstain", "B1_last_observed", "B2_windowed_damped_cv", "B3_ou_kalman", B4_METHOD_ID)

    print("[Week3] Phases 2A/3/5: Evaluating DFL LOMO (7 matches) & Metrica zero-shot (3 matches) at cutoffs 5/10/15/20 s...", flush=True)
    dfl_by_cutoff: dict[str, dict[str, list[dict[str, object]]]] = {str(c): {m: [] for m in methods} for c in age_cutoffs}
    met_by_cutoff: dict[str, dict[str, list[dict[str, object]]]] = {str(c): {m: [] for m in methods} for c in age_cutoffs}
    dfl_per_match_10s: dict[str, dict[str, dict[str, object]]] = {m: {} for m in methods}
    met_per_match_10s: dict[str, dict[str, dict[str, object]]] = {m: {} for m in methods}

    for mid in dfl_ids:
        pm = dfl_prep[mid]
        tl_map = _build_entity_timelines(pm)
        for m in methods:
            recs, gt_l, cam_l = _collect_match_predictions(pm, m, locked_lomo_params[mid].get(m), eval_stride=2)
            for c in age_cutoffs:
                r = evaluate_predictions_for_match(
                    recs, gt_l, cam_l, horizons_s=horizons, horizon_tol_s=htol, max_age_s=c,
                    compute_hdr_and_kde=True, entity_timelines=tl_map,
                )
                dfl_by_cutoff[str(c)][m].append(r)
                if c == 10.0:
                    dfl_per_match_10s[m][mid] = r
        print(
            f"  [DFL {mid} @10s fixed keys] "
            f"B1_FDE={dfl_per_match_10s['B1_last_observed'][mid][VIS_CAMERA_EXCLUDED]['fde_m']} (spd12={dfl_per_match_10s['B1_last_observed'][mid][VIS_CAMERA_EXCLUDED]['step_speed_gt_12mps_rate']}) | "
            f"B2_FDE={dfl_per_match_10s['B2_windowed_damped_cv'][mid][VIS_CAMERA_EXCLUDED]['fde_m']} | "
            f"B3_FDE={dfl_per_match_10s['B3_ou_kalman'][mid][VIS_CAMERA_EXCLUDED]['fde_m']} | "
            f"B4_FDE={dfl_per_match_10s[B4_METHOD_ID][mid][VIS_CAMERA_EXCLUDED]['fde_m']}",
            flush=True,
        )

    for mid in metrica_ids:
        pm = met_prep[mid]
        tl_map = _build_entity_timelines(pm)
        for m in methods:
            recs, gt_l, cam_l = _collect_match_predictions(pm, m, locked_consensus.get(m), eval_stride=2)
            for c in age_cutoffs:
                r = evaluate_predictions_for_match(
                    recs, gt_l, cam_l, horizons_s=horizons, horizon_tol_s=htol, max_age_s=c,
                    compute_hdr_and_kde=True, entity_timelines=tl_map,
                )
                met_by_cutoff[str(c)][m].append(r)
                if c == 10.0:
                    met_per_match_10s[m][mid] = r
        print(
            f"  [Metrica {mid} @10s fixed keys] "
            f"B1_FDE={met_per_match_10s['B1_last_observed'][mid][VIS_CAMERA_EXCLUDED]['fde_m']} (spd12={met_per_match_10s['B1_last_observed'][mid][VIS_CAMERA_EXCLUDED]['step_speed_gt_12mps_rate']}) | "
            f"B2_FDE={met_per_match_10s['B2_windowed_damped_cv'][mid][VIS_CAMERA_EXCLUDED]['fde_m']} | "
            f"B3_FDE={met_per_match_10s['B3_ou_kalman'][mid][VIS_CAMERA_EXCLUDED]['fde_m']} | "
            f"B4_FDE={met_per_match_10s[B4_METHOD_ID][mid][VIS_CAMERA_EXCLUDED]['fde_m']}",
            flush=True,
        )

    age_window_sensitivity = {"dfl_lomo": {}, "metrica_zero_shot": {}}
    for c in age_cutoffs:
        ck = str(c)
        age_window_sensitivity["dfl_lomo"][ck] = {
            m: aggregate_match_metrics(dfl_by_cutoff[ck][m], VIS_CAMERA_EXCLUDED) for m in methods
        }
        age_window_sensitivity["metrica_zero_shot"][ck] = {
            m: aggregate_match_metrics(met_by_cutoff[ck][m], VIS_CAMERA_EXCLUDED) for m in methods
        }

    # Also summarize in_fov_detector_miss calibration at 10s
    in_fov_miss_10s = {
        "dfl_lomo": {m: aggregate_match_metrics(dfl_by_cutoff["10.0"][m], VIS_IN_FOV_DETECTOR_MISS) for m in methods},
        "metrica_zero_shot": {m: aggregate_match_metrics(met_by_cutoff["10.0"][m], VIS_IN_FOV_DETECTOR_MISS) for m in methods},
    }

    # Phase 5: Paired per-match comparisons at primary 10.0 s window
    paired_comparisons = {
        "dfl_lomo_10s": {
            "B2_vs_B3": compute_paired_match_comparisons(
                dfl_ids, dfl_by_cutoff["10.0"]["B2_windowed_damped_cv"], dfl_by_cutoff["10.0"]["B3_ou_kalman"],
                method_a="B2_windowed_damped_cv", method_b="B3_ou_kalman",
            ),
            "B2_vs_B4_oracle": compute_paired_match_comparisons(
                dfl_ids, dfl_by_cutoff["10.0"]["B2_windowed_damped_cv"], dfl_by_cutoff["10.0"][B4_METHOD_ID],
                method_a="B2_windowed_damped_cv", method_b=B4_METHOD_ID,
            ),
            "B3_vs_B4_oracle": compute_paired_match_comparisons(
                dfl_ids, dfl_by_cutoff["10.0"]["B3_ou_kalman"], dfl_by_cutoff["10.0"][B4_METHOD_ID],
                method_a="B3_ou_kalman", method_b=B4_METHOD_ID,
            ),
        },
        "metrica_zero_shot_10s": {
            "B2_vs_B3": compute_paired_match_comparisons(
                metrica_ids, met_by_cutoff["10.0"]["B2_windowed_damped_cv"], met_by_cutoff["10.0"]["B3_ou_kalman"],
                method_a="B2_windowed_damped_cv", method_b="B3_ou_kalman",
            ),
            "B2_vs_B4_oracle": compute_paired_match_comparisons(
                metrica_ids, met_by_cutoff["10.0"]["B2_windowed_damped_cv"], met_by_cutoff["10.0"][B4_METHOD_ID],
                method_a="B2_windowed_damped_cv", method_b=B4_METHOD_ID,
            ),
            "B3_vs_B4_oracle": compute_paired_match_comparisons(
                metrica_ids, met_by_cutoff["10.0"]["B3_ou_kalman"], met_by_cutoff["10.0"][B4_METHOD_ID],
                method_a="B3_ou_kalman", method_b=B4_METHOD_ID,
            ),
        },
    }

    # ---- Phase 2B, 2C & Phase 3 Robustness Audits on Representative Subset (DFL-MAT-J03WMX Period 1) ----
    print("[Week3] Phases 2B/2C/3: Running KDE subsampling, Energy Score, support-margin, grid-step & seed sensitivity on J03WMX P1...", flush=True)
    ref_pm = dfl_prep["DFL-MAT-J03WMX"]
    b2_p1_recs, b2_p1_gt, b2_p1_cam = _collect_match_predictions(ref_pm, "B2_windowed_damped_cv", locked_consensus["B2_windowed_damped_cv"], eval_stride=2, periods_subset=[1])
    b3_p1_recs, b3_p1_gt, b3_p1_cam = _collect_match_predictions(ref_pm, "B3_ou_kalman", locked_consensus["B3_ou_kalman"], eval_stride=2, periods_subset=[1])
    b4_p1_recs, b4_p1_gt, b4_p1_cam = _collect_match_predictions(ref_pm, B4_METHOD_ID, locked_consensus[B4_METHOD_ID], eval_stride=2, periods_subset=[1])

    # 2B: KDE/HDR subsampling bias audit (full stride=1 vs systematic stride=5 vs seeded_random stride=5)
    kde_subsampling_audit = {}
    for label, method_sel, stride_sel, s_sel in (
        ("full_stride1", "full", 1, None),
        ("systematic_stride5", "systematic_stride", 5, None),
        ("seeded_random_stride5_s101", "seeded_random", 5, 101),
        ("seeded_random_stride5_s202", "seeded_random", 5, 202),
        ("seeded_random_stride5_s303", "seeded_random", 5, 303),
    ):
        rk = evaluate_predictions_for_match(
            b4_p1_recs, b4_p1_gt, b4_p1_cam, horizons_s=horizons, horizon_tol_s=htol, max_age_s=10.0,
            kde_stride=stride_sel, kde_selection_method=method_sel, kde_selection_seed=s_sel,
        )[VIS_CAMERA_EXCLUDED]
        kde_subsampling_audit[label] = {
            "kde_subsampling": rk["kde_subsampling"],
            "kde_nll_in_support_nats": rk["kde_nll_in_support_nats"],
            "hdr_coverage": rk["hdr_coverage"],
            "hdr_area_m2": rk["hdr_area_m2"],
        }

    # 2C: Energy Score numerical sensitivity (Gaussian M=32/128/512 & seeds; Particle cap=48/128/256 & seeds)
    es_sensitivity = {"gaussian_b3": {}, "gaussian_b2": {}, "particle_b4_cap": {}, "particle_b4_conditioning_seed": {}}
    for m_mc in (32, 128, 512):
        r_b3 = evaluate_predictions_for_match(b3_p1_recs, b3_p1_gt, b3_p1_cam, max_age_s=10.0, compute_hdr_and_kde=False, gauss_mc_samples=m_mc, rng_seed=999)[VIS_CAMERA_EXCLUDED]
        r_b2 = evaluate_predictions_for_match(b2_p1_recs, b2_p1_gt, b2_p1_cam, max_age_s=10.0, compute_hdr_and_kde=False, gauss_mc_samples=m_mc, rng_seed=999)[VIS_CAMERA_EXCLUDED]
        es_sensitivity["gaussian_b3"][f"M={m_mc}_seed999"] = r_b3["energy_score_m"]
        es_sensitivity["gaussian_b2"][f"M={m_mc}_seed999"] = r_b2["energy_score_m"]
    for s_mc in (999, 1001, 1002):
        r_b3 = evaluate_predictions_for_match(b3_p1_recs, b3_p1_gt, b3_p1_cam, max_age_s=10.0, compute_hdr_and_kde=False, gauss_mc_samples=32, rng_seed=s_mc)[VIS_CAMERA_EXCLUDED]
        es_sensitivity["gaussian_b3"][f"M=32_seed{s_mc}"] = r_b3["energy_score_m"]
    for pcap in (48, 64, 128, 256):
        r_b4 = evaluate_predictions_for_match(b4_p1_recs, b4_p1_gt, b4_p1_cam, max_age_s=10.0, compute_hdr_and_kde=False, particle_es_cap=pcap)[VIS_CAMERA_EXCLUDED]
        es_sensitivity["particle_b4_cap"][f"cap={pcap}"] = r_b4["energy_score_m"]
    for b4_seed in (seed + 500, seed + 600, seed + 700):
        b4_cfg_s = B4Config(b3=cons_b3, n_particles=b4_particles, pitch_margin_m=b4_margin, seed=b4_seed)
        recs_s, gt_s, cam_s = _collect_match_predictions(ref_pm, B4_METHOD_ID, b4_cfg_s, eval_stride=2, periods_subset=[1])
        r_s = evaluate_predictions_for_match(recs_s, gt_s, cam_s, max_age_s=10.0, compute_hdr_and_kde=False)[VIS_CAMERA_EXCLUDED]
        es_sensitivity["particle_b4_conditioning_seed"][f"seed={b4_seed}"] = {
            "mde_m": r_s["mde_m"],
            "energy_score_m": r_s["energy_score_m"],
        }

    # Phase 3 robustness: Support margin (2, 5, 8 m), KDE grid resolution (1.5, 2.5, 4.0 m), camera/dropout seeds
    support_margin_sensitivity = {}
    for mg in (2.0, 5.0, 8.0):
        b4_cfg_m = B4Config(b3=cons_b3, n_particles=b4_particles, pitch_margin_m=mg, seed=seed + 500)
        recs_m, gt_m, cam_m = _collect_match_predictions(ref_pm, B4_METHOD_ID, b4_cfg_m, eval_stride=2, periods_subset=[1])
        r_m = evaluate_predictions_for_match(recs_m, gt_m, cam_m, max_age_s=10.0, compute_hdr_and_kde=True)[VIS_CAMERA_EXCLUDED]
        support_margin_sensitivity[f"margin={mg}m"] = {
            "out_of_support_targets": r_m["out_of_support_targets"],
            "mde_m": r_m["mde_m"],
            "energy_score_m": r_m["energy_score_m"],
            "kde_nll_in_support_nats": r_m["kde_nll_in_support_nats"],
            "hdr90_cov": r_m["hdr_coverage"]["90"],
            "hdr90_area_m2": r_m["hdr_area_m2"]["90"],
        }

    kde_grid_sensitivity = {}
    for gstep in (1.5, 2.5, 4.0):
        r_g = evaluate_predictions_for_match(
            b4_p1_recs, b4_p1_gt, b4_p1_cam, max_age_s=10.0, kde_stride=5, kde_grid_step_m=gstep
        )[VIS_CAMERA_EXCLUDED]
        kde_grid_sensitivity[f"step={gstep}m"] = {
            "kde_nll_in_support_nats": r_g["kde_nll_in_support_nats"],
            "hdr_coverage": r_g["hdr_coverage"],
            "hdr_area_m2": r_g["hdr_area_m2"],
        }

    camera_seed_sensitivity = {}
    ref_p1_only = [ref_pm.periods[0]]
    for c_seed in (seed, seed + 10, seed + 20):
        d_cfg = DetectorDropoutConfig(miss_rate=drop_cfg.miss_rate, mean_burst_steps=drop_cfg.mean_burst_steps, seed=drop_cfg.seed + (c_seed - seed))
        pm_s = PreparedMatch("dfl_idsse", "DFL-MAT-J03WMX", ref_p1_only, policy_id, d_cfg, c_seed)
        r2_s = evaluate_predictions_for_match(*_collect_match_predictions(pm_s, "B2_windowed_damped_cv", locked_consensus["B2_windowed_damped_cv"], eval_stride=2), max_age_s=10.0)[VIS_CAMERA_EXCLUDED]
        r3_s = evaluate_predictions_for_match(*_collect_match_predictions(pm_s, "B3_ou_kalman", locked_consensus["B3_ou_kalman"], eval_stride=2), max_age_s=10.0)[VIS_CAMERA_EXCLUDED]
        r4_s = evaluate_predictions_for_match(*_collect_match_predictions(pm_s, B4_METHOD_ID, locked_consensus[B4_METHOD_ID], eval_stride=2), max_age_s=10.0)[VIS_CAMERA_EXCLUDED]
        camera_seed_sensitivity[f"seed={c_seed}"] = {
            "offscreen_fraction": pm_s.visibility_summary["offscreen_fraction"],
            "B2_mde_es": [r2_s["mde_m"], r2_s["energy_score_m"]],
            "B3_mde_es": [r3_s["mde_m"], r3_s["energy_score_m"]],
            "B4_mde_es": [r4_s["mde_m"], r4_s["energy_score_m"]],
        }

    report = {
        "audit_id": "week3_evaluation_integrity_calibration_leakage_audit_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "phase1_period_identity_audit": phase1_audit,
        "phase2_in_fov_detector_miss_10s": in_fov_miss_10s,
        "phase2b_kde_subsampling_bias_j03wmx_p1": kde_subsampling_audit,
        "phase2c_energy_score_sensitivity_j03wmx_p1": es_sensitivity,
        "phase3_age_window_sensitivity": age_window_sensitivity,
        "phase3_support_margin_sensitivity_j03wmx_p1": support_margin_sensitivity,
        "phase3_kde_grid_resolution_sensitivity_j03wmx_p1": kde_grid_sensitivity,
        "phase3_camera_seed_sensitivity_j03wmx_p1": camera_seed_sensitivity,
        "phase5_paired_match_comparisons": paired_comparisons,
    }
    write_json(out_path / "week3_audit_results.json", report)
    print(f"\n[Week3] Audit complete in {report['elapsed_s']}s -> {out_path / 'week3_audit_results.json'}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Run Week 3 evaluation integrity, calibration, and sensitivity audit.")
    p.add_argument("--config", default="research/real_data/configs/week2_benchmark.json")
    p.add_argument("--week2-results", default="data/external/normalized/week2_outputs/week2_benchmark_results.json")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out-dir", default="data/external/normalized/week3_outputs")
    a = p.parse_args()
    run_week3_audit(a.config, a.week2_results, a.normalized_root, a.out_dir)


if __name__ == "__main__":
    main()
