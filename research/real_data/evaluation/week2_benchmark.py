"""Reproducible Week 2 benchmark runner: DFL LOMO, Fortuna grouped check, Metrica zero-shot.

STRICT DISCIPLINE:
- Camera trajectories are simulated causally at 25 Hz and sliced to 5 Hz inference steps.
- Every fold tunes B1/B2/B3 hyperparameters strictly on training matches only.
- Evaluation scores are aggregated at the match level (never claiming frame-level statistical significance).
- Large per-frame artifacts stay under Git-ignored `data/external/normalized/week2_outputs/`.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
from evaluation.data_loader import PeriodTrackingData, load_period_tracking
from evaluation.week2_metrics import (
    aggregate_match_metrics,
    compute_paired_match_comparisons,
    evaluate_predictions_for_match,
)
from loaders.common_schema import write_json
from visibility.mask import inside_viewport
from visibility.policies import DEFAULT_CAMERA_POLICIES, CameraFrameState, simulate_camera_trajectory
from visibility.visibility_sim import (
    DetectorDropoutConfig,
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
    VIS_VISIBLE_DETECTED,
    simulate_visibility_labels,
)


class PreparedMatch:
    """Simulated camera + hidden-GT visibility container for one full match (Period 1 + Period 2)."""

    def __init__(
        self,
        dataset: str,
        match_id: str,
        periods: list[PeriodTrackingData],
        policy_id: str,
        dropout_cfg: DetectorDropoutConfig,
        seed: int,
    ):
        self.dataset = dataset
        self.match_id = match_id
        self.periods = periods
        self.policy_id = policy_id
        self.dropout_cfg = dropout_cfg
        self.seed = seed
        self.camera_states_by_period: dict[int, list[CameraFrameState]] = {}
        self.categories_by_period: dict[int, np.ndarray] = {}
        self.obs_xy_by_period: dict[int, np.ndarray] = {}
        self.visibility_summary: dict[str, object] = {}

        policy = DEFAULT_CAMERA_POLICIES[policy_id]
        vis_counts: Counter[str] = Counter()
        visible_players_per_frame: list[int] = []
        frustum_areas: list[float] = []

        for pdata in periods:
            p_seed = seed + pdata.period * 101 + sum(ord(c) for c in match_id)
            cam_sub = simulate_camera_trajectory(
                pdata.ball_frame_ids_full,
                pdata.ball_timestamps_full,
                pdata.ball_xy_full,
                pdata.ball_observed_full,
                policy,
                pitch_length_m=pdata.pitch_length_m,
                pitch_width_m=pdata.pitch_width_m,
                seed=p_seed,
                emit_indices=pdata.sample_indices_in_full,
            )
            p_drop = DetectorDropoutConfig(
                miss_rate=dropout_cfg.miss_rate,
                mean_burst_steps=dropout_cfg.mean_burst_steps,
                seed=dropout_cfg.seed + pdata.period * 131 + sum(ord(c) for c in match_id),
            )
            cats, obs_xy = simulate_visibility_labels(
                pdata.positions_xy,
                pdata.gt_available,
                cam_sub,
                dropout_cfg=p_drop,
            )
            self.camera_states_by_period[pdata.period] = cam_sub
            self.categories_by_period[pdata.period] = cats
            self.obs_xy_by_period[pdata.period] = obs_xy

            for cat_val in (VIS_VISIBLE_DETECTED, VIS_IN_FOV_DETECTOR_MISS, VIS_CAMERA_EXCLUDED):
                vis_counts[cat_val] += int(np.sum(cats == cat_val))
            vis_counts_per_f = np.sum((cats == VIS_VISIBLE_DETECTED) | (cats == VIS_IN_FOV_DETECTOR_MISS), axis=1)
            visible_players_per_frame.extend(vis_counts_per_f.tolist())
            frustum_areas.extend([c.visible_area_m2 for c in cam_sub])

        total_gt = sum(vis_counts.values())
        self.visibility_summary = {
            "match_id": match_id,
            "policy_id": policy_id,
            "counts": dict(vis_counts),
            "offscreen_fraction": round(vis_counts[VIS_CAMERA_EXCLUDED] / max(total_gt, 1), 4),
            "in_fov_miss_fraction": round(vis_counts[VIS_IN_FOV_DETECTOR_MISS] / max(total_gt, 1), 4),
            "median_in_fov_players": round(float(np.median(visible_players_per_frame)), 2),
            "mean_in_fov_players": round(float(np.mean(visible_players_per_frame)), 2),
            "mean_frustum_area_m2": round(float(np.mean(frustum_areas)), 1),
        }


def _evaluate_method_on_match(
    prep: PreparedMatch,
    method: str,
    params: object,
    *,
    horizons_s: tuple[float, ...],
    horizon_tol_s: float,
    max_age_s: float = 10.0,
    eval_stride: int = 1,
    compute_hdr_and_kde: bool = True,
) -> dict[str, object]:
    """Run one causal baseline across all periods & entities of a match, then score."""
    all_records = []
    gt_lookup: dict[tuple[int, int, str], np.ndarray] = {}
    cam_lookup: dict[tuple[int, int], CameraFrameState] = {}
    entity_timelines: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    b4_path_counts: dict[str, int] = {
        "importance_sampling": 0,
        "deterministic_grid_fallback": 0,
        "abstained_unresolved_complement": 0,
    }

    for pdata in prep.periods:
        cam_sub = prep.camera_states_by_period[pdata.period]
        cats = prep.categories_by_period[pdata.period]
        obs_xy = prep.obs_xy_by_period[pdata.period]
        for cs in cam_sub:
            cam_lookup[(pdata.period, cs.frame_id)] = cs

        n_ent = len(pdata.entity_ids)
        for i in range(n_ent):
            eid = pdata.entity_ids[i]
            # Restrict to active stint where player has GT available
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
            entity_timelines[(pdata.period, eid)] = (ts, v_cats, gt_av, float(pdata.timestamps_s[-1]))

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
                    path_counts_out=b4_path_counts,
                )
                recs = [recs[idx] for idx in np.flatnonzero(eval_mask)]
            else:
                raise ValueError(f"Unknown method: {method}")

            # Pass ALL eligible missing targets (including cold-start and > max_age_s) so
            # evaluate_predictions_for_match reports both overall and age-windowed coverage.
            for rec in recs:
                gt_lookup[(pdata.period, rec.frame_id, rec.entity_id)] = gt_by_fid[rec.frame_id]
                all_records.append(rec)

    res = evaluate_predictions_for_match(
        all_records,
        gt_lookup,
        cam_lookup,
        horizons_s=horizons_s,
        horizon_tol_s=horizon_tol_s,
        max_age_s=max_age_s,
        compute_hdr_and_kde=compute_hdr_and_kde,
        entity_timelines=entity_timelines,
    )
    if method == B4_METHOD_ID:
        res[VIS_CAMERA_EXCLUDED]["b4_sampling_path_counts"] = dict(b4_path_counts)
    return res


def _tune_on_train_matches(
    train_matches: list[PreparedMatch],
    cfg: dict[str, object],
    score_cache: dict[tuple[object, ...], float | None] | None = None,
    *,
    split_label: str = "unspecified",
    on_tune_call=None,
) -> dict[str, object]:
    """Tune B1, B2, B3 hyperparameters strictly on `train_matches` minimizing match-mean Energy Score.

    `score_cache` memoizes pure single-match scores keyed by full identity
    `(dataset, match_id, policy_id, seed, dropout_cfg, max_age, tune_stride, method, config)`
    so cached scores can never collide across different matches, policies, seeds, or age windows.
    """
    if on_tune_call is not None:
        on_tune_call(split_label, [m.match_id for m in train_matches], [m.dataset for m in train_matches])

    grid = cfg["tuning_grid"]
    horizons = tuple(cfg["horizons_s"])
    htol = float(cfg["horizon_tolerance_s"])
    max_age = float(cfg["max_offscreen_age_s"])
    cache = score_cache if score_cache is not None else {}

    # Tune using strided steps (stride=5 => 1 Hz evaluation samples during grid search) for fast exact tuning
    tune_stride = 5

    def _match_es(m: PreparedMatch, method: str, cand: object) -> float | None:
        key = (m.dataset, m.match_id, m.policy_id, m.seed, m.dropout_cfg, max_age, tune_stride, method, cand)
        if key not in cache:
            cache[key] = _evaluate_method_on_match(
                m, method, cand, horizons_s=horizons, horizon_tol_s=htol,
                max_age_s=max_age, eval_stride=tune_stride, compute_hdr_and_kde=False,
            )[VIS_CAMERA_EXCLUDED]["energy_score_m"]
            if len(cache) % 25 == 0:
                print(f"    [tune-cache] evaluated {len(cache)} (match, config) pairs...", flush=True)
        return cache[key]

    # B1 grid
    best_b1_score = float("inf")
    best_b1 = B1Config()
    for d in grid["b1_diffusivity_m2ps"]:
        cand = B1Config(diffusivity_m2ps=float(d))
        scores = [_match_es(m, "B1_last_observed", cand) for m in train_matches]
        mean_sc = float(np.mean([s for s in scores if s is not None]))
        if mean_sc < best_b1_score:
            best_b1_score = mean_sc
            best_b1 = cand

    # B2 grid
    best_b2_score = float("inf")
    best_b2 = B2Config()
    for w in grid["b2_window_s"]:
        for g in grid["b2_damping_gamma"]:
            for q in grid["b2_q_pos"]:
                cand = B2Config(window_s=float(w), damping_gamma=float(g), q_pos_m2ps2=float(q))
                scores = [_match_es(m, "B2_windowed_damped_cv", cand) for m in train_matches]
                mean_sc = float(np.mean([s for s in scores if s is not None]))
                if mean_sc < best_b2_score:
                    best_b2_score = mean_sc
                    best_b2 = cand

    # B3 grid (also governs B4's underlying OU-Kalman prior!)
    best_b3_score = float("inf")
    best_b3 = B3Config()
    for th in grid["b3_theta"]:
        for sa in grid["b3_sigma_a"]:
            for sm in grid["b3_sigma_meas"]:
                cand = B3Config(theta=float(th), sigma_a=float(sa), sigma_meas=float(sm))
                scores = [_match_es(m, "B3_ou_kalman", cand) for m in train_matches]
                mean_sc = float(np.mean([s for s in scores if s is not None]))
                if mean_sc < best_b3_score:
                    best_b3_score = mean_sc
                    best_b3 = cand

    b4_margin = float(cfg.get("b4_support_margin_m", 5.0))
    return {
        "B1_last_observed": best_b1,
        "B2_windowed_damped_cv": best_b2,
        "B3_ou_kalman": best_b3,
        B4_METHOD_ID: B4Config(
            b3=best_b3,
            n_particles=int(cfg["b4_particles"]),
            pitch_margin_m=b4_margin,
            seed=int(cfg["seed"]) + 500,
        ),
    }


def _evaluate_all_methods(
    prep: PreparedMatch,
    tuned: dict[str, object],
    cfg: dict[str, object],
    *,
    eval_stride: int = 2,
) -> dict[str, dict[str, object]]:
    horizons = tuple(cfg["horizons_s"])
    htol = float(cfg["horizon_tolerance_s"])
    max_age = float(cfg["max_offscreen_age_s"])
    res = {}
    for method in (
        "B0_abstain",
        "B1_last_observed",
        "B2_windowed_damped_cv",
        "B3_ou_kalman",
        B4_METHOD_ID,
    ):
        res[method] = _evaluate_method_on_match(
            prep,
            method,
            tuned.get(method),
            horizons_s=horizons,
            horizon_tol_s=htol,
            max_age_s=max_age,
            eval_stride=eval_stride,
            compute_hdr_and_kde=True,
        )
    return res


def _load_match_periods(norm_root: Path, dataset: str, match_id: str, inference_fps: float, cache_dir: Path) -> list[PeriodTrackingData]:
    mdir = norm_root / dataset / match_id
    p_files = sorted(mdir.glob("tracking_p*.csv*"))
    if not p_files:
        raise FileNotFoundError(f"No tracking files in {mdir}")
    return [load_period_tracking(pf, inference_fps=inference_fps, cache_dir=cache_dir) for pf in p_files]


def run_split_protocol(
    dfl_prepared: dict[str, PreparedMatch],
    metrica_prepared: dict[str, PreparedMatch],
    cfg: dict[str, object],
    *,
    eval_stride: int = 2,
    on_tune_call=None,
) -> dict[str, object]:
    """Execute the locked DFL LOMO + Fortuna grouped + Metrica zero-shot protocol with train-only tuning.

    Exposed separately from disk I/O so automated leakage tests can spy directly on every tuning
    invocation (`on_tune_call(split_label, train_match_ids, train_datasets)`) without loading
    multi-gigabyte tracking files.
    """
    seed = int(cfg["seed"])
    fortuna_ids = list(cfg["fortuna_dusseldorf_matches"])
    non_fortuna_ids = list(cfg["non_fortuna_dfl_matches"])
    dfl_ids = sorted(fortuna_ids + non_fortuna_ids)
    metrica_ids = list(cfg["metrica_zero_shot_matches"])

    # 1. Primary: 7-fold Leave-One-Match-Out on DFL
    print("\n[Week2] Running 7-fold DFL Leave-One-Match-Out (train-only tuning)...", flush=True)
    score_cache: dict[tuple[object, ...], float | None] = {}
    lomo_folds = []
    lomo_by_method: dict[str, list[dict[str, object]]] = {
        m: [] for m in ("B0_abstain", "B1_last_observed", "B2_windowed_damped_cv", "B3_ou_kalman", B4_METHOD_ID)
    }
    tuned_b1_list, tuned_b2_list, tuned_b3_list = [], [], []

    for test_mid in dfl_ids:
        train_list = [dfl_prepared[m] for m in dfl_ids if m != test_mid]
        tuned = _tune_on_train_matches(
            train_list,
            cfg,
            score_cache=score_cache,
            split_label=f"dfl_lomo_test={test_mid}",
            on_tune_call=on_tune_call,
        )
        tuned_b1_list.append(tuned["B1_last_observed"])
        tuned_b2_list.append(tuned["B2_windowed_damped_cv"])
        tuned_b3_list.append(tuned["B3_ou_kalman"])

        fold_res = _evaluate_all_methods(dfl_prepared[test_mid], tuned, cfg, eval_stride=eval_stride)
        for m, r in fold_res.items():
            lomo_by_method[m].append(r)
        lomo_folds.append(
            {
                "test_match": test_mid,
                "tuned_params": {k: vars(v) if k != B4_METHOD_ID else {**vars(v.b3), "pitch_margin_m": v.pitch_margin_m, "n_particles": v.n_particles} for k, v in tuned.items()},
                "metrics": fold_res,
            }
        )
        print(
            f"  [LOMO test={test_mid}] "
            f"B1_MDE={fold_res['B1_last_observed'][VIS_CAMERA_EXCLUDED]['mde_m']} | "
            f"B2_MDE={fold_res['B2_windowed_damped_cv'][VIS_CAMERA_EXCLUDED]['mde_m']} | "
            f"B3_MDE={fold_res['B3_ou_kalman'][VIS_CAMERA_EXCLUDED]['mde_m']} | "
            f"B4_MDE={fold_res[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]['mde_m']} "
            f"(B4_ES={fold_res[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]['energy_score_m']}, "
            f"B4_FOVviol={fold_res[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]['sample_fov_violation_rate']}, "
            f"B4_OOS={fold_res[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]['out_of_support_targets']})",
            flush=True,
        )

    lomo_summary = {
        m: {
            VIS_CAMERA_EXCLUDED: aggregate_match_metrics(lomo_by_method[m], VIS_CAMERA_EXCLUDED),
            VIS_IN_FOV_DETECTOR_MISS: aggregate_match_metrics(lomo_by_method[m], VIS_IN_FOV_DETECTOR_MISS),
        }
        for m in lomo_by_method
    }

    dfl_paired = {
        "B2_vs_B3": compute_paired_match_comparisons(
            dfl_ids, lomo_by_method["B2_windowed_damped_cv"], lomo_by_method["B3_ou_kalman"],
            method_a="B2_windowed_damped_cv", method_b="B3_ou_kalman",
        ),
        "B2_vs_B4_oracle": compute_paired_match_comparisons(
            dfl_ids, lomo_by_method["B2_windowed_damped_cv"], lomo_by_method[B4_METHOD_ID],
            method_a="B2_windowed_damped_cv", method_b=B4_METHOD_ID,
        ),
        "B3_vs_B4_oracle": compute_paired_match_comparisons(
            dfl_ids, lomo_by_method["B3_ou_kalman"], lomo_by_method[B4_METHOD_ID],
            method_a="B3_ou_kalman", method_b=B4_METHOD_ID,
        ),
    }

    # 2. Secondary: Fortuna Düsseldorf Grouped Sensitivity Check
    print("\n[Week2] Running Fortuna Düsseldorf grouped sensitivity analysis...", flush=True)

    # Direction A: Tune on 2 non-Fortuna matches -> evaluate on 5 Fortuna matches
    tuned_non_fortuna = _tune_on_train_matches(
        [dfl_prepared[m] for m in non_fortuna_ids],
        cfg,
        score_cache=score_cache,
        split_label="fortuna_train_non_fortuna_test_fortuna",
        on_tune_call=on_tune_call,
    )
    fortuna_test_by_m: dict[str, list[dict[str, object]]] = {m: [] for m in lomo_by_method}
    for mid in fortuna_ids:
        r = _evaluate_all_methods(dfl_prepared[mid], tuned_non_fortuna, cfg, eval_stride=eval_stride)
        for m in fortuna_test_by_m:
            fortuna_test_by_m[m].append(r[m])

    # Direction B: Tune on 5 Fortuna matches -> evaluate on 2 non-Fortuna matches
    tuned_fortuna = _tune_on_train_matches(
        [dfl_prepared[m] for m in fortuna_ids],
        cfg,
        score_cache=score_cache,
        split_label="fortuna_train_fortuna_test_non_fortuna",
        on_tune_call=on_tune_call,
    )
    non_fortuna_test_by_m: dict[str, list[dict[str, object]]] = {m: [] for m in lomo_by_method}
    for mid in non_fortuna_ids:
        r = _evaluate_all_methods(dfl_prepared[mid], tuned_fortuna, cfg, eval_stride=eval_stride)
        for m in non_fortuna_test_by_m:
            non_fortuna_test_by_m[m].append(r[m])

    fortuna_sensitivity = {
        "note": "Small-sample grouped team-held-out sensitivity analysis (5 Fortuna vs 2 non-Fortuna matches); not population-level statistical evidence.",
        "train_non_fortuna_test_fortuna_5": {
            m: aggregate_match_metrics(fortuna_test_by_m[m], VIS_CAMERA_EXCLUDED) for m in fortuna_test_by_m
        },
        "train_fortuna_test_non_fortuna_2": {
            m: aggregate_match_metrics(non_fortuna_test_by_m[m], VIS_CAMERA_EXCLUDED) for m in non_fortuna_test_by_m
        },
    }

    # 3. External: Metrica Zero-Shot (using consensus DFL-tuned parameters, zero tuning on Metrica!)
    print("\n[Week2] Running Metrica Sports zero-shot evaluation (no Metrica tuning)...", flush=True)
    consensus_b1 = Counter(tuned_b1_list).most_common(1)[0][0]
    consensus_b2 = Counter(tuned_b2_list).most_common(1)[0][0]
    consensus_b3 = Counter(tuned_b3_list).most_common(1)[0][0]
    b4_margin = float(cfg.get("b4_support_margin_m", 5.0))
    dfl_consensus = {
        "B1_last_observed": consensus_b1,
        "B2_windowed_damped_cv": consensus_b2,
        "B3_ou_kalman": consensus_b3,
        B4_METHOD_ID: B4Config(
            b3=consensus_b3,
            n_particles=int(cfg["b4_particles"]),
            pitch_margin_m=b4_margin,
            seed=seed + 500,
        ),
    }

    metrica_per_match = []
    metrica_by_method: dict[str, list[dict[str, object]]] = {m: [] for m in lomo_by_method}
    for mid in metrica_ids:
        res = _evaluate_all_methods(metrica_prepared[mid], dfl_consensus, cfg, eval_stride=eval_stride)
        for m in metrica_by_method:
            metrica_by_method[m].append(res[m])
        metrica_per_match.append({"match_id": mid, "metrics": res})
        print(
            f"  [Metrica zero-shot {mid}] "
            f"B1_MDE={res['B1_last_observed'][VIS_CAMERA_EXCLUDED]['mde_m']} | "
            f"B2_MDE={res['B2_windowed_damped_cv'][VIS_CAMERA_EXCLUDED]['mde_m']} | "
            f"B3_MDE={res['B3_ou_kalman'][VIS_CAMERA_EXCLUDED]['mde_m']} | "
            f"B4_MDE={res[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]['mde_m']} "
            f"(B4_ES={res[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]['energy_score_m']}, "
            f"B4_OOS={res[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]['out_of_support_targets']})",
            flush=True,
        )

    metrica_summary = {
        m: {
            VIS_CAMERA_EXCLUDED: aggregate_match_metrics(metrica_by_method[m], VIS_CAMERA_EXCLUDED),
            VIS_IN_FOV_DETECTOR_MISS: aggregate_match_metrics(metrica_by_method[m], VIS_IN_FOV_DETECTOR_MISS),
        }
        for m in metrica_by_method
    }

    metrica_paired = {
        "B2_vs_B3": compute_paired_match_comparisons(
            metrica_ids, metrica_by_method["B2_windowed_damped_cv"], metrica_by_method["B3_ou_kalman"],
            method_a="B2_windowed_damped_cv", method_b="B3_ou_kalman",
        ),
        "B2_vs_B4_oracle": compute_paired_match_comparisons(
            metrica_ids, metrica_by_method["B2_windowed_damped_cv"], metrica_by_method[B4_METHOD_ID],
            method_a="B2_windowed_damped_cv", method_b=B4_METHOD_ID,
        ),
        "B3_vs_B4_oracle": compute_paired_match_comparisons(
            metrica_ids, metrica_by_method["B3_ou_kalman"], metrica_by_method[B4_METHOD_ID],
            method_a="B3_ou_kalman", method_b=B4_METHOD_ID,
        ),
    }

    return {
        "dfl_lomo_summary": lomo_summary,
        "dfl_lomo_folds": lomo_folds,
        "dfl_lomo_paired_comparisons": dfl_paired,
        "fortuna_grouped_sensitivity": fortuna_sensitivity,
        "dfl_consensus_objects": dfl_consensus,
        "metrica_zero_shot_consensus_params": {
            "B1_last_observed": vars(consensus_b1),
            "B2_windowed_damped_cv": vars(consensus_b2),
            "B3_ou_kalman": vars(consensus_b3),
        },
        "metrica_zero_shot_summary": metrica_summary,
        "metrica_zero_shot_per_match": metrica_per_match,
        "metrica_zero_shot_paired_comparisons": metrica_paired,
    }


def run_benchmark(config_path: str | Path, norm_root: str | Path, out_dir: str | Path) -> dict[str, object]:
    t0 = time.perf_counter()
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    norm_path = Path(norm_root)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache_dir = norm_path / "cache_5hz"

    inf_fps = float(cfg["inference_fps"])
    seed = int(cfg["seed"])
    policy_id = str(cfg["primary_camera_policy"])
    drop_cfg = DetectorDropoutConfig(**cfg["detector_dropout"])

    dfl_ids = sorted(cfg["fortuna_dusseldorf_matches"] + cfg["non_fortuna_dfl_matches"])
    metrica_ids = list(cfg["metrica_zero_shot_matches"])

    print(f"[Week2] Loading 7 DFL + 3 Metrica matches at {inf_fps} Hz (camera at 25 Hz)...", flush=True)
    dfl_prepared: dict[str, PreparedMatch] = {}
    for mid in dfl_ids:
        periods = _load_match_periods(norm_path, "dfl_idsse", mid, inf_fps, cache_dir)
        dfl_prepared[mid] = PreparedMatch("dfl_idsse", mid, periods, policy_id, drop_cfg, seed)
        print(f"  [DFL] {mid}: {dfl_prepared[mid].visibility_summary}", flush=True)

    metrica_prepared: dict[str, PreparedMatch] = {}
    for mid in metrica_ids:
        periods = _load_match_periods(norm_path, "metrica", mid, inf_fps, cache_dir)
        metrica_prepared[mid] = PreparedMatch("metrica", mid, periods, policy_id, drop_cfg, seed)
        print(f"  [Metrica] {mid}: {metrica_prepared[mid].visibility_summary}", flush=True)

    split_out = run_split_protocol(dfl_prepared, metrica_prepared, cfg, eval_stride=2)
    dfl_consensus = split_out["dfl_consensus_objects"]
    b4_margin = float(cfg.get("b4_support_margin_m", 5.0))

    # 4. Camera policy sensitivity comparison on reference match DFL-MAT-J03WMX (+ legacy rectangular mask comparison)
    print("\n[Week2] Running 4-policy camera sensitivity check on DFL-MAT-J03WMX...", flush=True)
    ref_periods = dfl_prepared["DFL-MAT-J03WMX"].periods
    policy_comparison = {}
    for pid in cfg["camera_policies"]:
        pm = PreparedMatch("dfl_idsse", "DFL-MAT-J03WMX", ref_periods, pid, drop_cfg, seed)
        r = _evaluate_all_methods(pm, dfl_consensus, cfg, eval_stride=4)
        policy_comparison[pid] = {
            "visibility_summary": pm.visibility_summary,
            "B3_offscreen": {
                "mde_m": r["B3_ou_kalman"][VIS_CAMERA_EXCLUDED]["mde_m"],
                "energy_score_m": r["B3_ou_kalman"][VIS_CAMERA_EXCLUDED]["energy_score_m"],
                "sample_fov_violation_rate": r["B3_ou_kalman"][VIS_CAMERA_EXCLUDED]["sample_fov_violation_rate"],
            },
            "B4_oracle_ablation_offscreen": {
                "mde_m": r[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]["mde_m"],
                "energy_score_m": r[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]["energy_score_m"],
                "sample_fov_violation_rate": r[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]["sample_fov_violation_rate"],
                "out_of_support_targets": r[B4_METHOD_ID][VIS_CAMERA_EXCLUDED]["out_of_support_targets"],
            },
        }

    # Legacy rectangular pitch-space mask reference comparison on DFL-MAT-J03WMX Period 1 (45m x 54m box around ball)
    p1 = ref_periods[0]
    rect_in_fov_counts = []
    for idx_sub, idx_full in enumerate(p1.sample_indices_in_full):
        bx = float(p1.ball_xy_full[idx_full, 0]) if p1.ball_observed_full[idx_full] else p1.pitch_length_m / 2.0
        by = float(p1.ball_xy_full[idx_full, 1]) if p1.ball_observed_full[idx_full] else p1.pitch_width_m / 2.0
        cnt = 0
        for e_i in range(len(p1.entity_ids)):
            if p1.gt_available[idx_sub, e_i] and inside_viewport(
                float(p1.positions_xy[idx_sub, e_i, 0]),
                float(p1.positions_xy[idx_sub, e_i, 1]),
                center_x_m=bx, center_y_m=by, width_m=45.0, height_m=54.0,
            ):
                cnt += 1
        rect_in_fov_counts.append(cnt)
    policy_comparison["legacy_rect_45x54_reference"] = {
        "note": "Non-projective axis-aligned rectangle reference from visibility/mask.py (ignores perspective foreshortening and pan/zoom lag).",
        "median_in_fov_players_p1": round(float(np.median(rect_in_fov_counts)), 2),
        "mean_in_fov_players_p1": round(float(np.mean(rect_in_fov_counts)), 2),
        "area_m2": 45.0 * 54.0,
    }

    report = {
        "experiment_id": cfg["experiment_id"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "config": cfg,
        "epistemic_notice": (
            "Synthetic projective broadcast camera simulator (NOT physically calibrated to real broadcast lenses; "
            "parameter ranges weakly bounded by SNGS-021 visible-player lower bounds)."
        ),
        "oracle_ablation_notice": (
            f"{B4_METHOD_ID} is an oracle-conditioned geometric ablation (uses_oracle_visibility_category=True) "
            "that receives both the exact synthetic visibility category and exact simulated camera frustum V_t. "
            "Zero sample-FOV violation is constraint satisfaction by construction, not deployable off-screen detection. "
            "B3_ou_kalman is the non-oracle OU-Kalman baseline."
        ),
        "kde_nll_comparability_notice": (
            f"{B4_METHOD_ID} kde_nll_in_support_nats is a truncated Silverman-bandwidth 2D KDE density normalized "
            f"over Support \\ V_t (Support = [-{b4_margin}, L+{b4_margin}] x [-{b4_margin}, W+{b4_margin}]). "
            "It is NOT directly comparable to B1-B3 unbounded analytical Gaussian NLL on R^2; Energy Score is the "
            "primary cross-family proper scoring rule."
        ),
        "dfl_visibility_summaries": {m: dfl_prepared[m].visibility_summary for m in dfl_ids},
        "metrica_visibility_summaries": {m: metrica_prepared[m].visibility_summary for m in metrica_ids},
        "dfl_lomo_summary": split_out["dfl_lomo_summary"],
        "dfl_lomo_folds": split_out["dfl_lomo_folds"],
        "dfl_lomo_paired_comparisons": split_out["dfl_lomo_paired_comparisons"],
        "fortuna_grouped_sensitivity": split_out["fortuna_grouped_sensitivity"],
        "metrica_zero_shot_consensus_params": split_out["metrica_zero_shot_consensus_params"],
        "metrica_zero_shot_summary": split_out["metrica_zero_shot_summary"],
        "metrica_zero_shot_per_match": split_out["metrica_zero_shot_per_match"],
        "metrica_zero_shot_paired_comparisons": split_out["metrica_zero_shot_paired_comparisons"],
        "camera_policy_comparison_j03wmx": policy_comparison,
    }
    write_json(out_path / "week2_benchmark_results.json", report)
    print(f"\n[Week2] Done in {report['elapsed_s']}s -> {out_path / 'week2_benchmark_results.json'}", flush=True)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Run Week 2 projective camera + causal kinematic baseline benchmark.")
    p.add_argument("--config", default="research/real_data/configs/week2_benchmark.json")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out-dir", default="data/external/normalized/week2_outputs")
    a = p.parse_args()
    run_benchmark(a.config, a.normalized_root, a.out_dir)


if __name__ == "__main__":
    main()
