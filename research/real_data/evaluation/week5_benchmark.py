"""Week 5 Benchmark & Ablation Harness: Camera-Aware Probabilistic Negative-Observation Likelihood.

Preserves locked Week 2–4.1 protocols, runs a fast pilot (`--pilot`) or full 10-match evaluation
(7 DFL LOMO + 3 Metrica Zero-Shot + Ablations A–F + failure-case diagnostics), and writes results
to Git-ignored `data/external/normalized/week5_outputs/week5_benchmark_results.json`.

STRICT NON-LEAKAGE RULES:
- Estimators receive ONLY sanitized `EstimatedCameraObservation` (no simulator `ball_input`, no true
  camera polygon, no `visibility_categories`, no future frames).
- `p_det` selection per DFL LOMO fold uses strictly the 6 training matches (minimizing non-oracle
  proper NLL over all unobserved detections `D_t = 0`). Zero Metrica tuning.
- True camera frustum `unclipped_polygon_pitch` and true visibility labels are used strictly on the
  evaluation side to measure ground-truth accuracy, FOV consistency, and in-FOV miss safety.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.context import B5Config, B5_TEAM_METHOD_ID, run_b5_context_aware
from baselines.contract import PredictionRecord
from baselines.kinematic import B2Config
from baselines.negative_evidence import (
    NegativeEvidenceConfig,
    update_batch_gaussians_with_negative_evidence,
)
from evaluation.week2_benchmark import PreparedMatch, _load_match_periods
from evaluation.week2_metrics import (
    DEFAULT_AGE_BANDS,
    EPISODE_GAP_THRESHOLD_S,
    HDR_LEVELS,
    HDR_NOMINAL,
)
from evaluation.week4_benchmark import ContextPreparedMatch
from loaders.common_schema import write_json
from visibility.camera import points_in_polygon
from visibility.camera_uncertainty import (
    CAMERA_NOISE_PRESETS,
    CameraCalibrationNoiseConfig,
    EstimatedCameraObservation,
    permute_estimated_cameras_for_control,
    simulate_estimated_camera_observations,
)
from visibility.policies import CameraFrameState
from visibility.visibility_sim import (
    DetectorDropoutConfig,
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
)


def _point_to_polygon_edge_distance(pt: np.ndarray, poly: np.ndarray) -> float:
    """Minimum Euclidean distance from point `pt` (2,) to the boundary edges of polygon `poly` (M, 2)."""
    min_d = float("inf")
    m = len(poly)
    for i in range(m):
        a = poly[i]
        b = poly[(i + 1) % m]
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-12:
            d = float(np.linalg.norm(pt - a))
        else:
            t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
            d = float(np.linalg.norm(pt - (a + t * ab)))
        if d < min_d:
            min_d = d
    return min_d


def _collect_prior_records(
    cm: ContextPreparedMatch,
    b5_cfg: B5Config,
    *,
    eval_stride: int = 2,
) -> tuple[list[PredictionRecord], dict[tuple[int, int, str], np.ndarray], dict[tuple[int, int], CameraFrameState]]:
    """Run causal Gaussian prior (B2 or B5 variant) across all periods of a match."""
    all_recs: list[PredictionRecord] = []
    gt_lookup: dict[tuple[int, int, str], np.ndarray] = {}
    cam_lookup: dict[tuple[int, int], CameraFrameState] = {}

    for pdata in cm.periods:
        cam_sub = cm.base.camera_states_by_period[pdata.period]
        cats = cm.base.categories_by_period[pdata.period]
        obs_xy = cm.base.obs_xy_by_period[pdata.period]
        for cs in cam_sub:
            cam_lookup[(pdata.period, cs.frame_id)] = cs

        t_len, n_ent = cats.shape
        emit_mask = np.zeros((t_len, n_ent), dtype=bool)
        for i in range(n_ent):
            avail_idx = np.flatnonzero(pdata.gt_available[:, i])
            if len(avail_idx) < 5:
                continue
            s_i, e_i = int(avail_idx[0]), int(avail_idx[-1]) + 1
            lm = np.zeros(e_i - s_i, dtype=bool)
            lm[::eval_stride] = True
            lm &= pdata.gt_available[s_i:e_i, i] & (
                (cats[s_i:e_i, i] == VIS_CAMERA_EXCLUDED) | (cats[s_i:e_i, i] == VIS_IN_FOV_DETECTOR_MISS)
            )
            emit_mask[s_i:e_i, i] = lm
            for li in np.flatnonzero(lm):
                tg = s_i + int(li)
                gt_lookup[(pdata.period, int(pdata.frame_ids[tg]), pdata.entity_ids[i])] = pdata.positions_xy[tg, i]

        recs = run_b5_context_aware(
            match_id=cm.match_id,
            period=pdata.period,
            frame_ids=pdata.frame_ids,
            timestamps_s=pdata.timestamps_s,
            entity_ids=pdata.entity_ids,
            team_ids=pdata.team_ids,
            obs_xy=obs_xy,
            visibility_categories=cats,
            ball_obs_xy=cm.ball_obs_xy_by_period[pdata.period],
            cfg=b5_cfg,
            emit_mask=emit_mask,
        )
        all_recs.extend(recs)
    return all_recs, gt_lookup, cam_lookup


def _build_est_cam_lookup(
    cm: ContextPreparedMatch,
    noise_cfg: CameraCalibrationNoiseConfig,
    *,
    seed_base: int = 5001,
    shuffled_seed: int | None = None,
) -> dict[tuple[int, int], EstimatedCameraObservation]:
    out: dict[tuple[int, int], EstimatedCameraObservation] = {}
    mid_hash = sum(ord(c) for c in cm.match_id)
    for pdata in cm.periods:
        true_cams = cm.base.camera_states_by_period[pdata.period]
        est_cams = simulate_estimated_camera_observations(
            true_cams, noise_cfg, seed=seed_base + mid_hash + pdata.period * 97
        )
        if shuffled_seed is not None:
            est_cams = permute_estimated_cameras_for_control(
                est_cams, seed=shuffled_seed + mid_hash + pdata.period * 53
            )
        for ec in est_cams:
            out[(pdata.period, ec.frame_id)] = ec
    return out


def evaluate_negative_evidence_on_match(
    prior_records: list[PredictionRecord],
    gt_lookup: dict[tuple[int, int, str], np.ndarray],
    true_cam_lookup: dict[tuple[int, int], CameraFrameState],
    est_cam_lookup: dict[tuple[int, int], EstimatedCameraObservation],
    neg_cfg: NegativeEvidenceConfig,
    *,
    max_age_s: float = 10.0,
    horizons_s: tuple[float, ...] = (0.4, 1.0, 2.0, 3.0, 5.0, 8.0),
    horizon_tol_s: float = 0.2,
    compute_hdr: bool = True,
    return_per_record: bool = False,
) -> dict[str, Any]:
    """Evaluate negative-evidence filter across BOTH `camera_excluded_offscreen` and `in_fov_detector_miss`."""
    # Filter to non-abstained records within the evidence-age window
    kept: list[PredictionRecord] = []
    for r in prior_records:
        if r.abstained or r.mean_xy is None or r.cov_xy is None:
            continue
        if r.evidence_age_s is None or r.evidence_age_s > max_age_s:
            continue
        if r.visibility_category not in (VIS_CAMERA_EXCLUDED, VIS_IN_FOV_DETECTOR_MISS):
            continue
        kept.append(r)

    if not kept:
        return {"empty": True}

    means = np.vstack([r.mean_xy for r in kept])
    covs = np.stack([r.cov_xy for r in kept], axis=0)
    ys = np.vstack([gt_lookup[(r.period, r.frame_id, r.entity_id)] for r in kept])
    est_cams = [est_cam_lookup[(r.period, r.frame_id)] for r in kept]
    true_polys = [true_cam_lookup[(r.period, r.frame_id)].unclipped_polygon_pitch for r in kept]
    H_est = np.stack([c.est_homography_pitch_to_img for c in est_cams], axis=0)
    su = float(est_cams[0].boundary_sigma_u)
    sv = float(est_cams[0].boundary_sigma_v)

    upd = update_batch_gaussians_with_negative_evidence(
        means_prior=means,
        covs_prior=covs,
        H_est_batch=H_est,
        sigma_u=su,
        sigma_v=sv,
        cfg=neg_cfg,
        ys_eval=ys,
        true_polygons=true_polys,
        compute_hdr=compute_hdr,
    )

    mean_post = upd["mean_post"]
    es_all = upd["energy_score_m"]
    nll_all = upd["nll_exact_nats"]
    mass_true_fov = upd["post_mass_in_true_fov"]
    errs = np.linalg.norm(mean_post - ys, axis=1)
    if all(len(p) == 4 for p in true_polys):
        pa_all = np.stack(true_polys, axis=0)
        sa_all = 0.5 * np.sum(pa_all[:, :, 0] * np.roll(pa_all[:, :, 1], -1, axis=1) - pa_all[:, :, 1] * np.roll(pa_all[:, :, 0], -1, axis=1), axis=1)
        pa_all = np.where(sa_all[:, None, None] >= 0.0, pa_all, pa_all[:, ::-1, :])
        e_all = np.roll(pa_all, -1, axis=1) - pa_all
        r_all = mean_post[:, None, :] - pa_all
        c_all = e_all[:, :, 0] * r_all[:, :, 1] - e_all[:, :, 1] * r_all[:, :, 0]
        pt_in_true_fov = np.all(c_all >= -1e-9, axis=1).astype(np.float64)
    else:
        pt_in_true_fov = np.array(
            [1.0 if bool(points_in_polygon(mean_post[i], true_polys[i])) else 0.0 for i in range(len(kept))],
            dtype=np.float64,
        )
    cats_arr = np.array([r.visibility_category for r in kept], dtype=object)
    ages_arr = np.array([float(r.evidence_age_s) for r in kept], dtype=np.float64)

    def _summarize_subset(mask: np.ndarray, cat_name: str) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return {"count": 0}
        sub_err = errs[idx]
        sub_es = es_all[idx]
        sub_nll = nll_all[idx]
        sub_pfov = pt_in_true_fov[idx]
        sub_mfov = mass_true_fov[idx]
        sub_age = ages_arr[idx]

        # Window-censored episode FDE (exact Week 3 period-scoped 0.5 s gap rule)
        by_ent: dict[tuple[int, str], list[tuple[float, float]]] = {}
        for ii in idx:
            r = kept[int(ii)]
            by_ent.setdefault((r.period, r.entity_id), []).append((r.timestamp_s, float(errs[ii])))
        fde_vals = []
        for items in by_ent.values():
            items.sort(key=lambda x: x[0])
            for k in range(len(items)):
                if k == len(items) - 1 or (items[k + 1][0] - items[k][0]) > EPISODE_GAP_THRESHOLD_S:
                    fde_vals.append(items[k][1])

        out_cat: dict[str, Any] = {
            "category": cat_name,
            "count": int(len(idx)),
            "mde_m": round(float(np.mean(sub_err)), 4),
            "fde_m": round(float(np.mean(fde_vals)), 4) if fde_vals else None,
            "fde_episodes": int(len(fde_vals)),
            "energy_score_m": round(float(np.mean(sub_es)), 4),
            "nll_exact_nats": round(float(np.mean(sub_nll)), 4),
            "point_fov_violation_rate": round(float(np.mean(sub_pfov)), 4),
            "mean_mass_in_true_fov": round(float(np.mean(sub_mfov)), 4),
            "frac_gt_50pct_mass_in_true_fov": round(float(np.mean(sub_mfov > 0.5)), 4),
        }

        if compute_hdr and "hdr_cov" in upd:
            hdr_cov, hdr_signed, hdr_abs, hdr_area = {}, {}, {}, {}
            for lvl in HDR_LEVELS:
                emp = float(np.mean(upd["hdr_cov"][lvl][idx]))
                nom = HDR_NOMINAL[lvl]
                hdr_cov[lvl] = round(emp, 4)
                hdr_signed[lvl] = round(emp - nom, 4)
                hdr_abs[lvl] = round(abs(emp - nom), 4)
                hdr_area[lvl] = round(float(np.mean(upd["hdr_area_m2"][lvl][idx])), 2)
            out_cat["hdr_coverage"] = hdr_cov
            out_cat["hdr_signed_error"] = hdr_signed
            out_cat["hdr_abs_error"] = hdr_abs
            out_cat["hdr_area_m2"] = hdr_area

        # Horizons & age bands (for camera_excluded_offscreen)
        if cat_name == VIS_CAMERA_EXCLUDED:
            by_h = {}
            for h in horizons_s:
                hm = np.abs(sub_age - h) <= horizon_tol_s
                if np.any(hm):
                    h_idx = idx[hm]
                    entry = {
                        "count": int(len(h_idx)),
                        "mde_m": round(float(np.mean(errs[h_idx])), 4),
                        "energy_score_m": round(float(np.mean(es_all[h_idx])), 4),
                        "nll_exact_nats": round(float(np.mean(nll_all[h_idx])), 4),
                        "point_fov_violation_rate": round(float(np.mean(pt_in_true_fov[h_idx])), 4),
                        "mean_mass_in_true_fov": round(float(np.mean(mass_true_fov[h_idx])), 4),
                    }
                    if compute_hdr and "hdr_cov" in upd:
                        entry["hdr90_cov"] = round(float(np.mean(upd["hdr_cov"]["90"][h_idx])), 4)
                        entry["hdr90_area_m2"] = round(float(np.mean(upd["hdr_area_m2"]["90"][h_idx])), 2)
                    by_h[str(h)] = entry
            out_cat["by_horizon"] = by_h

            by_ab = {}
            for lbl, lo, hi in DEFAULT_AGE_BANDS:
                if hi > max_age_s + 1e-9:
                    continue
                am = (sub_age > lo) & (sub_age <= hi)
                if np.any(am):
                    a_idx = idx[am]
                    entry = {
                        "count": int(len(a_idx)),
                        "mde_m": round(float(np.mean(errs[a_idx])), 4),
                        "energy_score_m": round(float(np.mean(es_all[a_idx])), 4),
                        "nll_exact_nats": round(float(np.mean(nll_all[a_idx])), 4),
                        "point_fov_violation_rate": round(float(np.mean(pt_in_true_fov[a_idx])), 4),
                        "mean_mass_in_true_fov": round(float(np.mean(mass_true_fov[a_idx])), 4),
                    }
                    if compute_hdr and "hdr_cov" in upd:
                        entry["hdr_coverage"] = {lvl: round(float(np.mean(upd["hdr_cov"][lvl][a_idx])), 4) for lvl in HDR_LEVELS}
                        entry["hdr_area_m2"] = {lvl: round(float(np.mean(upd["hdr_area_m2"][lvl][a_idx])), 2) for lvl in HDR_LEVELS}
                    by_ab[lbl] = entry
            out_cat["by_age_band"] = by_ab
        return out_cat

    rep = {
        "method_id": neg_cfg.method_id,
        "camera_preset_id": est_cams[0].preset_id,
        "is_exact_camera_oracle": bool(est_cams[0].is_exact_camera_oracle),
        "p_det": float(neg_cfg.p_det),
        "strength": float(neg_cfg.strength),
        "hard_mask_mode": bool(neg_cfg.hard_mask_mode),
        VIS_CAMERA_EXCLUDED: _summarize_subset(cats_arr == VIS_CAMERA_EXCLUDED, VIS_CAMERA_EXCLUDED),
        VIS_IN_FOV_DETECTOR_MISS: _summarize_subset(cats_arr == VIS_IN_FOV_DETECTOR_MISS, VIS_IN_FOV_DETECTOR_MISS),
        "all_unobserved_D0": _summarize_subset(np.ones(len(kept), dtype=bool), "all_unobserved_D0"),
    }
    if return_per_record:
        rep["_per_record"] = {
            "records": kept,
            "mean_post": mean_post,
            "errs": errs,
            "es": es_all,
            "nll": nll_all,
            "pt_in_true_fov": pt_in_true_fov,
            "mass_true_fov": mass_true_fov,
            "ys": ys,
            "true_polys": true_polys,
        }
    return rep


def _macro_aggregate(match_reports: list[dict[str, Any]], cat: str) -> dict[str, Any]:
    """Compute match-level macro mean ± std across matches."""
    subs = [m[cat] for m in match_reports if cat in m and m[cat].get("count", 0) > 0]
    if not subs:
        return {"match_count": 0}
    out: dict[str, Any] = {
        "match_count": len(subs),
        "total_targets": int(sum(int(s["count"]) for s in subs)),
    }
    for key in (
        "mde_m", "fde_m", "energy_score_m", "nll_exact_nats",
        "point_fov_violation_rate", "mean_mass_in_true_fov", "frac_gt_50pct_mass_in_true_fov",
    ):
        vals = [float(s[key]) for s in subs if s.get(key) is not None]
        if vals:
            out[key] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    if all("hdr_coverage" in s for s in subs):
        out["hdr_coverage"] = {
            lvl: {
                "mean": round(float(np.mean([s["hdr_coverage"][lvl] for s in subs])), 4),
                "std": round(float(np.std([s["hdr_coverage"][lvl] for s in subs])), 4),
            }
            for lvl in HDR_LEVELS
        }
        out["hdr_area_m2"] = {
            lvl: {
                "mean": round(float(np.mean([s["hdr_area_m2"][lvl] for s in subs])), 2),
                "std": round(float(np.std([s["hdr_area_m2"][lvl] for s in subs])), 2),
            }
            for lvl in HDR_LEVELS
        }
    if all("by_horizon" in s for s in subs):
        horizons = sorted(subs[0]["by_horizon"].keys(), key=float)
        by_h = {}
        for h in horizons:
            hs = [s["by_horizon"][h] for s in subs if h in s["by_horizon"]]
            if hs:
                by_h[h] = {
                    k: {"mean": round(float(np.mean([x[k] for x in hs])), 4), "std": round(float(np.std([x[k] for x in hs])), 4)}
                    for k in ("mde_m", "energy_score_m", "nll_exact_nats", "point_fov_violation_rate", "mean_mass_in_true_fov")
                }
                if all("hdr90_cov" in x for x in hs):
                    by_h[h]["hdr90_cov"] = {"mean": round(float(np.mean([x["hdr90_cov"] for x in hs])), 4), "std": round(float(np.std([x["hdr90_cov"] for x in hs])), 4)}
                    by_h[h]["hdr90_area_m2"] = {"mean": round(float(np.mean([x["hdr90_area_m2"] for x in hs])), 2), "std": round(float(np.std([x["hdr90_area_m2"] for x in hs])), 2)}
        out["by_horizon"] = by_h
    if all("by_age_band" in s for s in subs):
        bands = list(subs[0]["by_age_band"].keys())
        by_ab = {}
        for ab in bands:
            bs = [s["by_age_band"][ab] for s in subs if ab in s["by_age_band"]]
            if bs:
                by_ab[ab] = {
                    k: {"mean": round(float(np.mean([x[k] for x in bs])), 4), "std": round(float(np.std([x[k] for x in bs])), 4)}
                    for k in ("mde_m", "energy_score_m", "nll_exact_nats", "point_fov_violation_rate", "mean_mass_in_true_fov")
                }
                if all("hdr_coverage" in x for x in bs):
                    by_ab[ab]["hdr_coverage"] = {
                        lvl: round(float(np.mean([x["hdr_coverage"][lvl] for x in bs])), 4) for lvl in HDR_LEVELS
                    }
                    by_ab[ab]["hdr_area_m2"] = {
                        lvl: round(float(np.mean([x["hdr_area_m2"][lvl] for x in bs])), 2) for lvl in HDR_LEVELS
                    }
        out["by_age_band"] = by_ab
    return out


def _paired_summary(match_ids: list[str], reps_a: list[dict], reps_b: list[dict], cat: str) -> dict[str, Any]:
    out = {}
    for key in ("mde_m", "fde_m", "energy_score_m", "nll_exact_nats", "point_fov_violation_rate", "mean_mass_in_true_fov"):
        rows = []
        for mid, ra, rb in zip(match_ids, reps_a, reps_b):
            va, vb = ra[cat].get(key), rb[cat].get(key)
            if va is not None and vb is not None:
                rows.append({"match_id": mid, "a": va, "b": vb, "diff_a_minus_b": round(va - vb, 4)})
        if rows:
            diffs = [r["diff_a_minus_b"] for r in rows]
            out[key] = {
                "mean_diff": round(float(np.mean(diffs)), 4),
                "std_diff": round(float(np.std(diffs)), 4),
                "n_a_better": int(sum(1 for d in diffs if d < -1e-6)),
                "n_b_better": int(sum(1 for d in diffs if d > 1e-6)),
                "per_match": rows,
            }
    return out


def _failure_case_diagnostics_j03wmx(
    cm: ContextPreparedMatch,
    prior_b5: list[PredictionRecord],
    gt_l: dict[tuple[int, int, str], np.ndarray],
    true_cam_l: dict[tuple[int, int], CameraFrameState],
    est_cam_l: dict[tuple[int, int], EstimatedCameraObservation],
    p_det_primary: float,
    boundary_thresh_m: float = 3.0,
    crowd_thresh_m: float = 2.5,
) -> dict[str, Any]:
    """Audit where negative evidence helps vs. hurts: counter-runs, GKs, boundary targets, crowded in-FOV misses."""
    base_rep = evaluate_negative_evidence_on_match(
        prior_b5, gt_l, true_cam_l, est_cam_l,
        NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B5_prior"),
        compute_hdr=False, return_per_record=True,
    )
    neg_rep = evaluate_negative_evidence_on_match(
        prior_b5, gt_l, true_cam_l, est_cam_l,
        NegativeEvidenceConfig(p_det=p_det_primary, strength=1.0, method_id="B5_neg_ev"),
        compute_hdr=False, return_per_record=True,
    )
    rb = base_rep["_per_record"]
    rn = neg_rep["_per_record"]
    recs = rb["records"]

    # 1. Documented J03WMX episodes
    episodes_out = {}
    for label, per, tag, t_lo, t_hi in (
        ("coord_sprint_J01APO", 2, "J01APO", 491.5, 502.0),
        ("counter_run_0002F5", 2, "0002F5", 2055.0, 2066.0),
        ("gk_late_push_0002DR", 2, "0002DR", 2909.0, 2919.5),
        ("weak_side_J01D1W", 2, "J01D1W", 2104.0, 2114.5),
    ):
        idx = [
            i for i, r in enumerate(recs)
            if r.period == per and tag in r.entity_id and t_lo <= r.timestamp_s <= t_hi
            and r.visibility_category == VIS_CAMERA_EXCLUDED
        ]
        if idx:
            episodes_out[label] = {
                "count": len(idx),
                "B5_mde_m": round(float(np.mean(rb["errs"][idx])), 3),
                "B5_neg_ev_mde_m": round(float(np.mean(rn["errs"][idx])), 3),
                "delta_mde_m": round(float(np.mean(rn["errs"][idx]) - np.mean(rb["errs"][idx])), 3),
                "B5_nll": round(float(np.mean(rb["nll"][idx])), 3),
                "B5_neg_ev_nll": round(float(np.mean(rn["nll"][idx])), 3),
                "B5_mass_in_fov": round(float(np.mean(rb["mass_true_fov"][idx])), 3),
                "B5_neg_ev_mass_in_fov": round(float(np.mean(rn["mass_true_fov"][idx])), 3),
            }

    # 2. Near-boundary targets (<= 3.0 m from true frustum edge) & Goalkeeper overall & Crowded in-FOV misses
    # Precompute frame positions lookup for crowd proximity check (eval-side ONLY)
    pos_by_pf: dict[tuple[int, int], tuple[np.ndarray, list[str]]] = {}
    for pdata in cm.periods:
        for t in range(len(pdata.frame_ids)):
            av = pdata.gt_available[t]
            pos_by_pf[(pdata.period, int(pdata.frame_ids[t]))] = (
                pdata.positions_xy[t, av],
                [pdata.entity_ids[j] for j in np.flatnonzero(av)],
            )

    near_off, near_in, gk_off, crowded_in, uncrowded_in = [], [], [], [], []
    for i, r in enumerate(recs):
        d_edge = _point_to_polygon_edge_distance(rb["ys"][i], rb["true_polys"][i])
        if r.visibility_category == VIS_CAMERA_EXCLUDED:
            if d_edge <= boundary_thresh_m:
                near_off.append(i)
            if ":goalkeeper:" in r.entity_id:
                gk_off.append(i)
        elif r.visibility_category == VIS_IN_FOV_DETECTOR_MISS:
            if d_edge <= boundary_thresh_m:
                near_in.append(i)
            pts_f, eids_f = pos_by_pf[(r.period, r.frame_id)]
            dists = [float(np.linalg.norm(rb["ys"][i] - pts_f[k])) for k, e in enumerate(eids_f) if e != r.entity_id]
            min_nbr = min(dists) if dists else 999.0
            (crowded_in if min_nbr <= crowd_thresh_m else uncrowded_in).append(i)

    def _grp(idxs: list[int]) -> dict[str, Any]:
        if not idxs:
            return {"count": 0}
        return {
            "count": len(idxs),
            "B5_mde_m": round(float(np.mean(rb["errs"][idxs])), 3),
            "B5_neg_ev_mde_m": round(float(np.mean(rn["errs"][idxs])), 3),
            "delta_mde_m": round(float(np.mean(rn["errs"][idxs]) - np.mean(rb["errs"][idxs])), 3),
            "B5_es_m": round(float(np.mean(rb["es"][idxs])), 3),
            "B5_neg_ev_es_m": round(float(np.mean(rn["es"][idxs])), 3),
            "delta_es_m": round(float(np.mean(rn["es"][idxs]) - np.mean(rb["es"][idxs])), 3),
            "B5_nll": round(float(np.mean(rb["nll"][idxs])), 3),
            "B5_neg_ev_nll": round(float(np.mean(rn["nll"][idxs])), 3),
            "delta_nll": round(float(np.mean(rn["nll"][idxs]) - np.mean(rb["nll"][idxs])), 3),
            "B5_pt_fov_viol": round(float(np.mean(rb["pt_in_true_fov"][idxs])), 4),
            "B5_neg_ev_pt_fov_viol": round(float(np.mean(rn["pt_in_true_fov"][idxs])), 4),
        }

    # 3. Top worst target-level regressions (B5_neg_ev vs B5_prior) on camera_excluded & in_fov_detector_miss
    off_diffs = [(float(rn["errs"][i] - rb["errs"][i]), i) for i, r in enumerate(recs) if r.visibility_category == VIS_CAMERA_EXCLUDED]
    in_diffs = [(float(rn["errs"][i] - rb["errs"][i]), i) for i, r in enumerate(recs) if r.visibility_category == VIS_IN_FOV_DETECTOR_MISS]
    off_diffs.sort(reverse=True)
    in_diffs.sort(reverse=True)

    def _top_records(pairs: list[tuple[float, int]], k: int = 5) -> list[dict[str, Any]]:
        seen = set()
        out = []
        for diff_m, idx in pairs:
            r = recs[idx]
            bucket = (r.period, r.entity_id, int(r.timestamp_s // 20.0))
            if bucket in seen:
                continue
            seen.add(bucket)
            out.append({
                "period": r.period,
                "timestamp_s": round(r.timestamp_s, 2),
                "entity_id": r.entity_id,
                "age_s": round(float(r.evidence_age_s), 2),
                "B5_err_m": round(float(rb["errs"][idx]), 2),
                "B5_neg_ev_err_m": round(float(rn["errs"][idx]), 2),
                "delta_err_m": round(diff_m, 2),
                "B5_nll": round(float(rb["nll"][idx]), 2),
                "B5_neg_ev_nll": round(float(rn["nll"][idx]), 2),
            })
            if len(out) >= k:
                break
        return out

    return {
        "documented_episodes": episodes_out,
        "near_boundary_offscreen_le_3m": _grp(near_off),
        "near_boundary_in_fov_miss_le_3m": _grp(near_in),
        "goalkeepers_offscreen_all": _grp(gk_off),
        "crowded_in_fov_miss_le_2p5m": _grp(crowded_in),
        "uncrowded_in_fov_miss_gt_2p5m": _grp(uncrowded_in),
        "worst_offscreen_regressions": _top_records(off_diffs, 5),
        "worst_in_fov_miss_regressions": _top_records(in_diffs, 5),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run Week 5 camera-aware negative-evidence benchmark.")
    p.add_argument("--config", default="research/real_data/configs/week5_negative_evidence.json")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out-dir", default="data/external/normalized/week5_outputs")
    p.add_argument("--pilot", action="store_true", help="Run fast single-match pilot on DFL-MAT-J03WMX only.")
    a = p.parse_args()

    t0 = time.perf_counter()
    w5_cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    w2 = json.loads(Path(a.normalized_root, "week2_outputs/week2_benchmark_results.json").read_text(encoding="utf-8"))
    w4 = json.loads(Path(a.normalized_root, "week4_outputs/week4_benchmark_results.json").read_text(encoding="utf-8"))
    w41 = json.loads(Path(a.normalized_root, "week4_outputs/week4_1_audit_results.json").read_text(encoding="utf-8"))

    w2_cfg = w2["config"]
    w4_cfg = w4["config"]
    norm_path = Path(a.normalized_root)
    cache_dir = norm_path / "cache_5hz"
    out_path = Path(a.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    inf_fps = float(w2_cfg["inference_fps"])
    policy_id = str(w2_cfg["primary_camera_policy"])
    seed = int(w2_cfg["seed"])
    drop_cfg = DetectorDropoutConfig(
        miss_rate=float(w2_cfg["detector_dropout"]["miss_rate"]),
        mean_burst_steps=float(w2_cfg["detector_dropout"]["mean_burst_steps"]),
        seed=int(w2_cfg["detector_dropout"]["seed"]),
    )
    ball_drop_cfg = DetectorDropoutConfig(
        miss_rate=float(w4_cfg["ball_dropout"]["miss_rate"]),
        mean_burst_steps=float(w4_cfg["ball_dropout"]["mean_burst_steps"]),
        seed=seed + int(w4_cfg["ball_dropout"]["seed_offset"]),
    )

    locked_b2 = B2Config(**w2["metrica_zero_shot_consensus_params"]["B2_windowed_damped_cv"])
    cons_team = w4["metrica_zero_shot_consensus_params"][B5_TEAM_METHOD_ID]
    b2_cfg = B5Config(b2=locked_b2, use_team_context=False, use_ball_context=False, method_id="B2_windowed_damped_cv")
    b5_all_cfg = B5Config(
        b2=locked_b2, use_team_context=True, use_ball_context=False,
        lambda_team=float(cons_team["lambda_team"]), pair_var_floor_m2=float(cons_team["pair_var_floor_m2"]),
        method_id="B5_all_history",
    )
    b5_ema_cfg = replace(b5_all_cfg, pair_memory_mode="ema", pair_ema_halflife_s=60.0, method_id="B5_ema_60s")
    noise_primary = CAMERA_NOISE_PRESETS[str(w5_cfg["primary_camera_noise_preset"])]
    noise_oracle = CAMERA_NOISE_PRESETS["exact_oracle"]
    cam_seed_off = int(w5_cfg["camera_noise_seed_offset"])
    shuf_seed = int(w5_cfg["shuffled_camera_control_seed"])
    max_age = float(w5_cfg["max_offscreen_age_s"])
    eval_stride = int(w5_cfg["eval_stride"])

    # ---- PILOT MODE (fast J03WMX validation) ----
    if a.pilot:
        print("[W5 Pilot] Loading DFL-MAT-J03WMX...", flush=True)
        ps = _load_match_periods(norm_path, "dfl_idsse", "DFL-MAT-J03WMX", inf_fps, cache_dir)
        cm = ContextPreparedMatch(PreparedMatch("dfl_idsse", "DFL-MAT-J03WMX", ps, policy_id, drop_cfg, seed), ball_drop_cfg)
        est_prim = _build_est_cam_lookup(cm, noise_primary, seed_base=cam_seed_off)
        est_ora = _build_est_cam_lookup(cm, noise_oracle, seed_base=cam_seed_off)
        est_shuf = _build_est_cam_lookup(cm, noise_primary, seed_base=cam_seed_off, shuffled_seed=shuf_seed)

        p_b2, gt_l, cam_l = _collect_prior_records(cm, b2_cfg, eval_stride=eval_stride)
        p_b5, _, _ = _collect_prior_records(cm, b5_all_cfg, eval_stride=eval_stride)
        p_ema, _, _ = _collect_prior_records(cm, b5_ema_cfg, eval_stride=eval_stride)

        pilot_runs = [
            ("B2", p_b2, est_prim, NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B2")),
            ("B2_neg_ev(0.85)", p_b2, est_prim, NegativeEvidenceConfig(p_det=0.85, strength=1.0, method_id="B2_neg_ev")),
            ("B5_all_hist", p_b5, est_prim, NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B5_all_history")),
            ("B5_neg_ev(0.50)", p_b5, est_prim, NegativeEvidenceConfig(p_det=0.50, strength=1.0, method_id="B5_neg_ev_050")),
            ("B5_neg_ev(0.70)", p_b5, est_prim, NegativeEvidenceConfig(p_det=0.70, strength=1.0, method_id="B5_neg_ev_070")),
            ("B5_neg_ev(0.85)", p_b5, est_prim, NegativeEvidenceConfig(p_det=0.85, strength=1.0, method_id="B5_neg_ev_085")),
            ("B5_neg_ev(0.92)", p_b5, est_prim, NegativeEvidenceConfig(p_det=0.92, strength=1.0, method_id="B5_neg_ev_092")),
            ("B5_ema60_neg_ev(0.85)", p_ema, est_prim, NegativeEvidenceConfig(p_det=0.85, strength=1.0, method_id="B5_ema60_neg_ev")),
            ("B5_exact_cam_oracle(0.85)", p_b5, est_ora, NegativeEvidenceConfig(p_det=0.85, strength=1.0, method_id="B5_exact_cam_oracle")),
            ("B5_hard_mask_diag", p_b5, est_prim, NegativeEvidenceConfig(hard_mask_mode=True, method_id="B5_hard_fov_mask_diag")),
            ("NC_shuffled_cam(0.85)", p_b5, est_shuf, NegativeEvidenceConfig(p_det=0.85, strength=1.0, method_id="NC_shuffled_camera")),
        ]
        print(f"[W5 Pilot] Running {len(pilot_runs)} variants ({time.perf_counter()-t0:.1f}s)...", flush=True)
        for lbl, precs, ecam, ncfg in pilot_runs:
            rep = evaluate_negative_evidence_on_match(precs, gt_l, cam_l, ecam, ncfg, max_age_s=max_age, compute_hdr=True)
            o = rep[VIS_CAMERA_EXCLUDED]
            m = rep[VIS_IN_FOV_DETECTOR_MISS]
            print(
                f"  {lbl:26s} | OFF: MDE={o['mde_m']:.3f} ES={o['energy_score_m']:.3f} NLL={o['nll_exact_nats']:.3f} "
                f"HDR90={o['hdr_coverage']['90']*100:.1f}%/{o['hdr_area_m2']['90']:.0f}m2 PtFOV={o['point_fov_violation_rate']*100:.2f}% MassFOV={o['mean_mass_in_true_fov']*100:.2f}% "
                f"| IN-FOV MISS: MDE={m['mde_m']:.3f} NLL={m['nll_exact_nats']:.3f}",
                flush=True,
            )
        print(f"[W5 Pilot] Finished in {time.perf_counter()-t0:.1f}s", flush=True)
        return

    # ---- FULL 10-MATCH BENCHMARK + ABLATIONS A–F ----
    dfl_ids = sorted(list(w2_cfg["fortuna_dusseldorf_matches"]) + list(w2_cfg["non_fortuna_dfl_matches"]))
    met_ids = list(w2_cfg["metrica_zero_shot_matches"])
    lomo_rhos = w41["audit_a_fusion_and_dependence"]["lomo_train_rhos"]
    dfl_mean_rho = w41["audit_a_fusion_and_dependence"]["dfl_mean_rho_b2_team"]

    print("[W5] Loading all 10 matches & generating causal priors + estimated camera trajectories...", flush=True)
    dfl_data: dict[str, dict[str, Any]] = {}
    for mid in dfl_ids:
        ps = _load_match_periods(norm_path, "dfl_idsse", mid, inf_fps, cache_dir)
        cm = ContextPreparedMatch(PreparedMatch("dfl_idsse", mid, ps, policy_id, drop_cfg, seed), ball_drop_cfg)
        p_b2, gt_l, cam_l = _collect_prior_records(cm, b2_cfg, eval_stride=eval_stride)
        p_b5, _, _ = _collect_prior_records(cm, b5_all_cfg, eval_stride=eval_stride)
        p_ema, _, _ = _collect_prior_records(cm, b5_ema_cfg, eval_stride=eval_stride)
        rho_f = lomo_rhos[mid]
        p_corr, _, _ = _collect_prior_records(
            cm,
            replace(b5_all_cfg, fusion_mode="corr_inflated", residual_corr_x=rho_f["rho_x_train"], residual_corr_y=rho_f["rho_y_train"], method_id="B5_corr_inflated"),
            eval_stride=eval_stride,
        )
        dfl_data[mid] = {
            "cm": cm, "gt_l": gt_l, "cam_l": cam_l,
            "p_b2": p_b2, "p_b5": p_b5, "p_ema": p_ema, "p_corr": p_corr,
            "est_prim": _build_est_cam_lookup(cm, noise_primary, seed_base=cam_seed_off),
            "est_ora": _build_est_cam_lookup(cm, noise_oracle, seed_base=cam_seed_off),
            "est_shuf": _build_est_cam_lookup(cm, noise_primary, seed_base=cam_seed_off, shuffled_seed=shuf_seed),
        }

    met_data: dict[str, dict[str, Any]] = {}
    for mid in met_ids:
        ps = _load_match_periods(norm_path, "metrica", mid, inf_fps, cache_dir)
        cm = ContextPreparedMatch(PreparedMatch("metrica", mid, ps, policy_id, drop_cfg, seed), ball_drop_cfg)
        p_b2, gt_l, cam_l = _collect_prior_records(cm, b2_cfg, eval_stride=eval_stride)
        p_b5, _, _ = _collect_prior_records(cm, b5_all_cfg, eval_stride=eval_stride)
        p_ema, _, _ = _collect_prior_records(cm, b5_ema_cfg, eval_stride=eval_stride)
        p_corr, _, _ = _collect_prior_records(
            cm,
            replace(b5_all_cfg, fusion_mode="corr_inflated", residual_corr_x=dfl_mean_rho["rho_x"], residual_corr_y=dfl_mean_rho["rho_y"], method_id="B5_corr_inflated"),
            eval_stride=eval_stride,
        )
        met_data[mid] = {
            "cm": cm, "gt_l": gt_l, "cam_l": cam_l,
            "p_b2": p_b2, "p_b5": p_b5, "p_ema": p_ema, "p_corr": p_corr,
            "est_prim": _build_est_cam_lookup(cm, noise_primary, seed_base=cam_seed_off),
            "est_ora": _build_est_cam_lookup(cm, noise_oracle, seed_base=cam_seed_off),
            "est_shuf": _build_est_cam_lookup(cm, noise_primary, seed_base=cam_seed_off, shuffled_seed=shuf_seed),
        }

    # Strict train-only DFL LOMO selection of p_det (minimizing non-oracle proper NLL over all D_t=0)
    print(f"[W5] Tuning p_det strictly on DFL training folds ({time.perf_counter()-t0:.1f}s)...", flush=True)
    pdet_grid = [float(x) for x in w5_cfg["p_det_tuning_grid_dfl_lomo"]]
    # Precompute per-match NLL over all_unobserved_D0 for each candidate p_det (no HDR needed for tuning)
    cand_nll_b5: dict[str, dict[float, float]] = {m: {} for m in dfl_ids}
    cand_nll_b2: dict[str, dict[float, float]] = {m: {} for m in dfl_ids}
    cand_nll_ema: dict[str, dict[float, float]] = {m: {} for m in dfl_ids}
    for m in dfl_ids:
        dd = dfl_data[m]
        for pd in pdet_grid:
            r5 = evaluate_negative_evidence_on_match(dd["p_b5"], dd["gt_l"], dd["cam_l"], dd["est_prim"], NegativeEvidenceConfig(p_det=pd), max_age_s=max_age, compute_hdr=False)
            r2 = evaluate_negative_evidence_on_match(dd["p_b2"], dd["gt_l"], dd["cam_l"], dd["est_prim"], NegativeEvidenceConfig(p_det=pd), max_age_s=max_age, compute_hdr=False)
            re = evaluate_negative_evidence_on_match(dd["p_ema"], dd["gt_l"], dd["cam_l"], dd["est_prim"], NegativeEvidenceConfig(p_det=pd), max_age_s=max_age, compute_hdr=False)
            cand_nll_b5[m][pd] = float(r5["all_unobserved_D0"]["nll_exact_nats"])
            cand_nll_b2[m][pd] = float(r2["all_unobserved_D0"]["nll_exact_nats"])
            cand_nll_ema[m][pd] = float(re["all_unobserved_D0"]["nll_exact_nats"])

    lomo_tuned_pdet: dict[str, dict[str, float]] = {}
    for test_mid in dfl_ids:
        tr = [m for m in dfl_ids if m != test_mid]
        best_b5 = min(pdet_grid, key=lambda pd: float(np.mean([cand_nll_b5[m][pd] for m in tr])))
        best_b2 = min(pdet_grid, key=lambda pd: float(np.mean([cand_nll_b2[m][pd] for m in tr])))
        best_ema = min(pdet_grid, key=lambda pd: float(np.mean([cand_nll_ema[m][pd] for m in tr])))
        lomo_tuned_pdet[test_mid] = {"B5_neg_ev": best_b5, "B2_neg_ev": best_b2, "B5_ema60_neg_ev": best_ema}

    # Consensus DFL p_det for Metrica zero-shot (ZERO Metrica tuning!)
    def _mode_pdet(key: str) -> float:
        vals = [lomo_tuned_pdet[m][key] for m in dfl_ids]
        return float(max(set(vals), key=vals.count))

    cons_pdet = {
        "B5_neg_ev": _mode_pdet("B5_neg_ev"),
        "B2_neg_ev": _mode_pdet("B2_neg_ev"),
        "B5_ema60_neg_ev": _mode_pdet("B5_ema60_neg_ev"),
    }
    print(f"[W5] DFL LOMO consensus p_det: {cons_pdet} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ---- Evaluate all 11 methods across 7 DFL LOMO & 3 Metrica Zero-Shot ----
    print(f"[W5] Evaluating all 11 methods across 10 matches ({time.perf_counter()-t0:.1f}s)...", flush=True)
    method_names = [
        "B2", "B5_all_history", "B5_ema_60s", "B5_corr_inflated",
        "B2_neg_ev", "B5_neg_ev", "B5_ema60_neg_ev",
        "B5_neg_ev_exact_cam_oracle_diag", "B5_hard_fov_mask_diag",
        "NC_zero_neg_ev", "NC_shuffled_camera_neg_ev",
    ]
    dfl_reps: dict[str, list[dict[str, Any]]] = {k: [] for k in method_names}
    met_reps: dict[str, list[dict[str, Any]]] = {k: [] for k in method_names}

    def _run_suite_for_match(dd: dict[str, Any], pd_b2: float, pd_b5: float, pd_ema: float, target_dict: dict[str, list]) -> None:
        specs = [
            ("B2", dd["p_b2"], dd["est_prim"], NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B2")),
            ("B5_all_history", dd["p_b5"], dd["est_prim"], NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B5_all_history")),
            ("B5_ema_60s", dd["p_ema"], dd["est_prim"], NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B5_ema_60s")),
            ("B5_corr_inflated", dd["p_corr"], dd["est_prim"], NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B5_corr_inflated")),
            ("B2_neg_ev", dd["p_b2"], dd["est_prim"], NegativeEvidenceConfig(p_det=pd_b2, strength=1.0, method_id="B2_neg_ev")),
            ("B5_neg_ev", dd["p_b5"], dd["est_prim"], NegativeEvidenceConfig(p_det=pd_b5, strength=1.0, method_id="B5_neg_ev")),
            ("B5_ema60_neg_ev", dd["p_ema"], dd["est_prim"], NegativeEvidenceConfig(p_det=pd_ema, strength=1.0, method_id="B5_ema60_neg_ev")),
            ("B5_neg_ev_exact_cam_oracle_diag", dd["p_b5"], dd["est_ora"], NegativeEvidenceConfig(p_det=pd_b5, strength=1.0, method_id="B5_neg_ev_exact_cam_oracle_diag")),
            ("B5_hard_fov_mask_diag", dd["p_b5"], dd["est_prim"], NegativeEvidenceConfig(hard_mask_mode=True, method_id="B5_hard_fov_mask_diag")),
            ("NC_zero_neg_ev", dd["p_b5"], dd["est_prim"], NegativeEvidenceConfig(p_det=pd_b5, strength=0.0, method_id="NC_zero_neg_ev")),
            ("NC_shuffled_camera_neg_ev", dd["p_b5"], dd["est_shuf"], NegativeEvidenceConfig(p_det=pd_b5, strength=1.0, method_id="NC_shuffled_camera_neg_ev")),
        ]
        for mname, precs, ecam, ncfg in specs:
            target_dict[mname].append(
                evaluate_negative_evidence_on_match(precs, dd["gt_l"], dd["cam_l"], ecam, ncfg, max_age_s=max_age, compute_hdr=True)
            )

    for mid in dfl_ids:
        tpd = lomo_tuned_pdet[mid]
        _run_suite_for_match(dfl_data[mid], tpd["B2_neg_ev"], tpd["B5_neg_ev"], tpd["B5_ema60_neg_ev"], dfl_reps)
    for mid in met_ids:
        _run_suite_for_match(met_data[mid], cons_pdet["B2_neg_ev"], cons_pdet["B5_neg_ev"], cons_pdet["B5_ema60_neg_ev"], met_reps)

    # ---- Ablations A–D & Failure Diagnostics on DFL-MAT-J03WMX ----
    print(f"[W5] Running Ablations A–D & failure diagnostics on DFL-MAT-J03WMX ({time.perf_counter()-t0:.1f}s)...", flush=True)
    j03 = dfl_data["DFL-MAT-J03WMX"]
    pdet_prim = cons_pdet["B5_neg_ev"]

    # Ablation A: Detection reliability sensitivity
    abl_a = {}
    for pd in w5_cfg["p_det_sensitivity_grid"]:
        r = evaluate_negative_evidence_on_match(
            j03["p_b5"], j03["gt_l"], j03["cam_l"], j03["est_prim"],
            NegativeEvidenceConfig(p_det=float(pd), strength=1.0 if pd > 0 else 0.0, method_id=f"pdet_{pd}"),
            max_age_s=max_age, compute_hdr=True,
        )
        abl_a[f"p_det={pd}"] = {
            VIS_CAMERA_EXCLUDED: r[VIS_CAMERA_EXCLUDED],
            VIS_IN_FOV_DETECTOR_MISS: r[VIS_IN_FOV_DETECTOR_MISS],
            "all_unobserved_D0": r["all_unobserved_D0"],
        }

    # Ablation B: Camera geometry uncertainty sensitivity
    abl_b = {}
    for preset_id in w5_cfg["camera_noise_ablation_presets"]:
        nc = CAMERA_NOISE_PRESETS[preset_id]
        ec_l = _build_est_cam_lookup(j03["cm"], nc, seed_base=cam_seed_off)
        r = evaluate_negative_evidence_on_match(
            j03["p_b5"], j03["gt_l"], j03["cam_l"], ec_l,
            NegativeEvidenceConfig(p_det=pdet_prim, strength=1.0, method_id=f"cam_{preset_id}"),
            max_age_s=max_age, compute_hdr=True,
        )
        abl_b[preset_id] = {
            "is_exact_camera_oracle": nc.is_exact_oracle,
            "sigma_aim_m": nc.sigma_aim_m,
            "sigma_hfov_deg": nc.sigma_hfov_deg,
            "boundary_sigma_u": nc.boundary_sigma_u,
            VIS_CAMERA_EXCLUDED: r[VIS_CAMERA_EXCLUDED],
            VIS_IN_FOV_DETECTOR_MISS: r[VIS_IN_FOV_DETECTOR_MISS],
            "all_unobserved_D0": r["all_unobserved_D0"],
        }

    # Ablation C: Synthetic detector dropout stress test (0% -> 25%) with fixed assumed p_det
    ref_periods = j03["cm"].periods
    abl_c = {}
    for mr in w5_cfg["dropout_sensitivity_rates"]:
        dc_m = DetectorDropoutConfig(miss_rate=float(mr), mean_burst_steps=drop_cfg.mean_burst_steps, seed=drop_cfg.seed)
        cm_d = ContextPreparedMatch(PreparedMatch("dfl_idsse", "DFL-MAT-J03WMX", ref_periods, policy_id, dc_m, seed), ball_drop_cfg)
        pb5_d, gtl_d, caml_d = _collect_prior_records(cm_d, b5_all_cfg, eval_stride=4)
        est_d = _build_est_cam_lookup(cm_d, noise_primary, seed_base=cam_seed_off)
        r_prior = evaluate_negative_evidence_on_match(pb5_d, gtl_d, caml_d, est_d, NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B5_prior"), max_age_s=max_age, compute_hdr=True)
        r_neg = evaluate_negative_evidence_on_match(pb5_d, gtl_d, caml_d, est_d, NegativeEvidenceConfig(p_det=pdet_prim, strength=1.0, method_id="B5_neg_ev"), max_age_s=max_age, compute_hdr=True)
        r_hard = evaluate_negative_evidence_on_match(pb5_d, gtl_d, caml_d, est_d, NegativeEvidenceConfig(hard_mask_mode=True, method_id="B5_hard_mask"), max_age_s=max_age, compute_hdr=True)
        abl_c[f"miss_rate={mr}"] = {
            "realized_in_fov_miss_frac": cm_d.base.visibility_summary["in_fov_miss_fraction"],
            "B5_prior": {VIS_CAMERA_EXCLUDED: r_prior[VIS_CAMERA_EXCLUDED], VIS_IN_FOV_DETECTOR_MISS: r_prior[VIS_IN_FOV_DETECTOR_MISS], "all_unobserved_D0": r_prior["all_unobserved_D0"]},
            "B5_neg_ev": {VIS_CAMERA_EXCLUDED: r_neg[VIS_CAMERA_EXCLUDED], VIS_IN_FOV_DETECTOR_MISS: r_neg[VIS_IN_FOV_DETECTOR_MISS], "all_unobserved_D0": r_neg["all_unobserved_D0"]},
            "B5_hard_mask_diag": {VIS_CAMERA_EXCLUDED: r_hard[VIS_CAMERA_EXCLUDED], VIS_IN_FOV_DETECTOR_MISS: r_hard[VIS_IN_FOV_DETECTOR_MISS], "all_unobserved_D0": r_hard["all_unobserved_D0"]},
        }

    # Ablation D: All 4 camera policies on DFL-MAT-J03WMX
    abl_d = {}
    for pid in w5_cfg["camera_policy_ablation_ids"]:
        cm_p = ContextPreparedMatch(PreparedMatch("dfl_idsse", "DFL-MAT-J03WMX", ref_periods, pid, drop_cfg, seed), ball_drop_cfg)
        pb2_p, gtl_p, caml_p = _collect_prior_records(cm_p, b2_cfg, eval_stride=4)
        pb5_p, _, _ = _collect_prior_records(cm_p, b5_all_cfg, eval_stride=4)
        est_p = _build_est_cam_lookup(cm_p, noise_primary, seed_base=cam_seed_off)
        r_b2 = evaluate_negative_evidence_on_match(pb2_p, gtl_p, caml_p, est_p, NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B2"), max_age_s=max_age, compute_hdr=True)
        r_b5 = evaluate_negative_evidence_on_match(pb5_p, gtl_p, caml_p, est_p, NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B5_prior"), max_age_s=max_age, compute_hdr=True)
        r_b5n = evaluate_negative_evidence_on_match(pb5_p, gtl_p, caml_p, est_p, NegativeEvidenceConfig(p_det=pdet_prim, strength=1.0, method_id="B5_neg_ev"), max_age_s=max_age, compute_hdr=True)
        abl_d[pid] = {
            "offscreen_fraction": cm_p.base.visibility_summary["offscreen_fraction"],
            "B2": {VIS_CAMERA_EXCLUDED: r_b2[VIS_CAMERA_EXCLUDED], VIS_IN_FOV_DETECTOR_MISS: r_b2[VIS_IN_FOV_DETECTOR_MISS]},
            "B5_prior": {VIS_CAMERA_EXCLUDED: r_b5[VIS_CAMERA_EXCLUDED], VIS_IN_FOV_DETECTOR_MISS: r_b5[VIS_IN_FOV_DETECTOR_MISS]},
            "B5_neg_ev": {VIS_CAMERA_EXCLUDED: r_b5n[VIS_CAMERA_EXCLUDED], VIS_IN_FOV_DETECTOR_MISS: r_b5n[VIS_IN_FOV_DETECTOR_MISS]},
        }

    fail_diag = _failure_case_diagnostics_j03wmx(
        j03["cm"], j03["p_b5"], j03["gt_l"], j03["cam_l"], j03["est_prim"],
        p_det_primary=pdet_prim,
        boundary_thresh_m=float(w5_cfg["boundary_near_threshold_m"]),
        crowd_thresh_m=float(w5_cfg["crowd_proximity_threshold_m"]),
    )

    report = {
        "experiment_id": w5_cfg["experiment_id"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "config": w5_cfg,
        "primary_camera_noise_preset": {
            "preset_id": noise_primary.preset_id,
            "description": noise_primary.description,
            "sigma_aim_m": noise_primary.sigma_aim_m,
            "sigma_hfov_deg": noise_primary.sigma_hfov_deg,
            "sigma_roll_deg": noise_primary.sigma_roll_deg,
            "ar1_tau_s": noise_primary.ar1_tau_s,
            "boundary_sigma_u": noise_primary.boundary_sigma_u,
            "boundary_sigma_v": noise_primary.boundary_sigma_v,
        },
        "lomo_tuned_pdet": lomo_tuned_pdet,
        "metrica_zero_shot_consensus_pdet": cons_pdet,
        "dfl_lomo_summary": {
            m: {
                VIS_CAMERA_EXCLUDED: _macro_aggregate(dfl_reps[m], VIS_CAMERA_EXCLUDED),
                VIS_IN_FOV_DETECTOR_MISS: _macro_aggregate(dfl_reps[m], VIS_IN_FOV_DETECTOR_MISS),
                "all_unobserved_D0": _macro_aggregate(dfl_reps[m], "all_unobserved_D0"),
            }
            for m in method_names
        },
        "metrica_zero_shot_summary": {
            m: {
                VIS_CAMERA_EXCLUDED: _macro_aggregate(met_reps[m], VIS_CAMERA_EXCLUDED),
                VIS_IN_FOV_DETECTOR_MISS: _macro_aggregate(met_reps[m], VIS_IN_FOV_DETECTOR_MISS),
                "all_unobserved_D0": _macro_aggregate(met_reps[m], "all_unobserved_D0"),
            }
            for m in method_names
        },
        "dfl_lomo_paired_comparisons": {
            "B5_neg_ev_vs_B5_all_history_offscreen": _paired_summary(dfl_ids, dfl_reps["B5_neg_ev"], dfl_reps["B5_all_history"], VIS_CAMERA_EXCLUDED),
            "B5_neg_ev_vs_B5_all_history_in_fov_miss": _paired_summary(dfl_ids, dfl_reps["B5_neg_ev"], dfl_reps["B5_all_history"], VIS_IN_FOV_DETECTOR_MISS),
            "B2_neg_ev_vs_B2_offscreen": _paired_summary(dfl_ids, dfl_reps["B2_neg_ev"], dfl_reps["B2"], VIS_CAMERA_EXCLUDED),
            "B5_ema60_neg_ev_vs_B5_ema_60s_offscreen": _paired_summary(dfl_ids, dfl_reps["B5_ema60_neg_ev"], dfl_reps["B5_ema_60s"], VIS_CAMERA_EXCLUDED),
            "B5_neg_ev_vs_NC_shuffled_camera_offscreen": _paired_summary(dfl_ids, dfl_reps["B5_neg_ev"], dfl_reps["NC_shuffled_camera_neg_ev"], VIS_CAMERA_EXCLUDED),
            "B5_neg_ev_vs_exact_cam_oracle_offscreen": _paired_summary(dfl_ids, dfl_reps["B5_neg_ev"], dfl_reps["B5_neg_ev_exact_cam_oracle_diag"], VIS_CAMERA_EXCLUDED),
            "B5_neg_ev_vs_hard_fov_mask_in_fov_miss": _paired_summary(dfl_ids, dfl_reps["B5_neg_ev"], dfl_reps["B5_hard_fov_mask_diag"], VIS_IN_FOV_DETECTOR_MISS),
        },
        "metrica_zero_shot_paired_comparisons": {
            "B5_neg_ev_vs_B5_all_history_offscreen": _paired_summary(met_ids, met_reps["B5_neg_ev"], met_reps["B5_all_history"], VIS_CAMERA_EXCLUDED),
            "B5_neg_ev_vs_B5_all_history_in_fov_miss": _paired_summary(met_ids, met_reps["B5_neg_ev"], met_reps["B5_all_history"], VIS_IN_FOV_DETECTOR_MISS),
            "B2_neg_ev_vs_B2_offscreen": _paired_summary(met_ids, met_reps["B2_neg_ev"], met_reps["B2"], VIS_CAMERA_EXCLUDED),
            "B5_ema60_neg_ev_vs_B5_ema_60s_offscreen": _paired_summary(met_ids, met_reps["B5_ema60_neg_ev"], met_reps["B5_ema_60s"], VIS_CAMERA_EXCLUDED),
            "B5_neg_ev_vs_NC_shuffled_camera_offscreen": _paired_summary(met_ids, met_reps["B5_neg_ev"], met_reps["NC_shuffled_camera_neg_ev"], VIS_CAMERA_EXCLUDED),
        },
        "ablation_a_pdet_sensitivity_j03wmx": abl_a,
        "ablation_b_camera_uncertainty_j03wmx": abl_b,
        "ablation_c_dropout_stress_j03wmx": abl_c,
        "ablation_d_camera_policies_j03wmx": abl_d,
        "failure_case_diagnostics_j03wmx": fail_diag,
    }

    out_file = out_path / "week5_benchmark_results.json"
    write_json(out_file, report)
    print(f"[W5] Full benchmark complete in {report['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
