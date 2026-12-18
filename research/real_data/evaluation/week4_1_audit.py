"""Week 4.1 Scientific Audit & Robustness Validation of B5_team_shape_context.

Covers Audits A-F rigorously without modifying B0-B4 or Week 4 benchmark outputs:
- Audit A: Empirical dependence between B2 and TeamOnly residuals (rho_x, rho_y), inter-teammate vote
  correlation, TeamOnly standalone variance calibration, and LOMO/zero-shot comparison of
  `tempered_pog` (Week 4 ref) vs. `fast_ci` (Niehsen 2002 CI) vs. `corr_inflated` (train-only rho).
- Audit B: Co-observation selection bias (jointly visible vs. target-offscreen relative offsets across
  all 10 matches, by entity type, age, and failure-case players) + temporal staleness sensitivity
  (`all_history` Welford vs. `rolling_window=300s` vs. `ema=180s` vs. `ema=60s`).
- Audit C: Stronger negative controls preserving per-frame availability masks:
  1) `NC_in_frame_id_swap` (camera-consistent same-frame teammate ID permutation)
  2) `NC_avail_preserving_team_shuffle` (within-visible-timestamps permutation per teammate)
  3) `NC_avail_preserving_ball_shuffle` (within-visible-timestamps ball permutation)
- Audit D: Camera FOV consistency audit (point/sample violations, predictive mass inside V_t,
  stratification by age/teammate count, per-match & top-player contributors).
- Audit F: 4-policy camera robustness + synthetic player-dropout sensitivity on DFL-MAT-J03WMX.

Writes compact JSON summary to Git-ignored `data/external/normalized/week4_outputs/week4_1_audit_results.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.context import (
    B5Config,
    B5_BALL_METHOD_ID,
    B5_TEAM_METHOD_ID,
    run_b5_context_aware,
)
from baselines.kinematic import B2Config
from evaluation.week2_benchmark import PreparedMatch, _load_match_periods
from evaluation.week2_metrics import (
    aggregate_match_metrics,
    compute_paired_match_comparisons,
    evaluate_predictions_for_match,
)
from evaluation.week4_benchmark import ContextPreparedMatch, _evaluate_b5_on_match
from loaders.common_schema import write_json
from visibility.camera import points_in_polygon
from visibility.policies import CameraFrameState
from visibility.visibility_sim import (
    DetectorDropoutConfig,
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
    VIS_VISIBLE_DETECTED,
)


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 5:
        return None
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-9 or sb < 1e-9:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def _audit_a_dependence_for_match(
    cm: ContextPreparedMatch,
    b5_cfg: B5Config,
    *,
    max_age_s: float = 10.0,
    eval_stride: int = 2,
) -> dict[str, object]:
    """Measure B2 vs TeamOnly residual correlation, inter-vote correlation, and TeamOnly calibration."""
    _, recs, gt_l, ctx_meta = _evaluate_b5_on_match(
        cm, b5_cfg, max_age_s=max_age_s, eval_stride=eval_stride, compute_hdr_and_kde=False, return_records_and_meta=True
    )
    e2_x, e2_y, et_x, et_y, vt_x, vt_y, ages, ncos = [], [], [], [], [], [], [], []
    for r in recs:
        if r.abstained or r.visibility_category != VIS_CAMERA_EXCLUDED:
            continue
        if r.evidence_age_s is None or r.evidence_age_s > max_age_s:
            continue
        key = (r.period, r.frame_id, r.entity_id)
        m = ctx_meta.get(key)
        if not m or not m.get("team_context_used"):
            continue
        y = gt_l[key]
        mu2 = np.asarray(m["mu_b2"], dtype=np.float64)
        mut = np.asarray(m["mu_team"], dtype=np.float64)
        vt = np.asarray(m["var_team"], dtype=np.float64)
        e2_x.append(float(y[0] - mu2[0]))
        e2_y.append(float(y[1] - mu2[1]))
        et_x.append(float(y[0] - mut[0]))
        et_y.append(float(y[1] - mut[1]))
        vt_x.append(float(vt[0]))
        vt_y.append(float(vt[1]))
        ages.append(float(r.evidence_age_s))
        ncos.append(int(m["n_coobs_teammates"]))

    e2x = np.asarray(e2_x)
    e2y = np.asarray(e2_y)
    etx = np.asarray(et_x)
    ety = np.asarray(et_y)
    vtx = np.asarray(vt_x)
    vty = np.asarray(vt_y)
    age_a = np.asarray(ages)
    nco_a = np.asarray(ncos)

    by_age = {}
    for lbl, lo, hi in (("(0,2]s", 0.0, 2.0), ("(2,5]s", 2.0, 5.0), ("(5,10]s", 5.0, 10.0)):
        msk = (age_a > lo) & (age_a <= hi)
        by_age[lbl] = {
            "count": int(np.sum(msk)),
            "rho_x": _pearson(e2x[msk], etx[msk]),
            "rho_y": _pearson(e2y[msk], ety[msk]),
        }

    by_k = {}
    for lbl, lo, hi in (("K=2", 2, 2), ("K=3-4", 3, 4), ("K=5+", 5, 20)):
        msk = (nco_a >= lo) & (nco_a <= hi)
        if np.any(msk):
            by_k[lbl] = {
                "count": int(np.sum(msk)),
                "rho_x": _pearson(e2x[msk], etx[msk]),
                "rho_y": _pearson(e2y[msk], ety[msk]),
                "team_rmse_x": round(float(np.sqrt(np.mean(etx[msk] ** 2))), 3),
                "team_pred_std_x": round(float(np.sqrt(np.mean(vtx[msk]))), 3),
                "team_rmse_y": round(float(np.sqrt(np.mean(ety[msk] ** 2))), 3),
                "team_pred_std_y": round(float(np.sqrt(np.mean(vty[msk]))), 3),
            }

    # Measure inter-teammate vote residual correlation on Period 1 (stride 10)
    vote_corrs_x, vote_corrs_y = [], []
    p1 = cm.periods[0]
    cats = cm.base.categories_by_period[p1.period]
    obs = cm.base.obs_xy_by_period[p1.period]
    t_len, n_ent = cats.shape
    same_team = np.array([[p1.team_ids[i] == p1.team_ids[j] and i != j for j in range(n_ent)] for i in range(n_ent)])
    pn = np.zeros((n_ent, n_ent))
    pm = np.zeros((n_ent, n_ent, 2))
    v1x, v2x, v1y, v2y = [], [], [], []
    for t in range(t_len):
        vis = np.all(np.isfinite(obs[t]), axis=1)
        v_idx = np.flatnonzero(vis)
        if len(v_idx) >= 2:
            pts = obs[t, v_idx]
            dm = pts[:, None, :] - pts[None, :, :]
            ii, jj = np.nonzero(same_team[np.ix_(v_idx, v_idx)])
            if len(ii) > 0:
                ig, jg = v_idx[ii], v_idx[jj]
                dv = dm[ii, jj]
                pn[ig, jg] += 1.0
                pm[ig, jg] += (dv - pm[ig, jg]) / pn[ig, jg][:, None]
        if t % 10 != 0:
            continue
        for i in np.flatnonzero((cats[t] == VIS_CAMERA_EXCLUDED) & p1.gt_available[t]):
            js = [int(j) for j in v_idx if same_team[i, j] and pn[i, j] >= 5]
            if len(js) >= 2:
                y = p1.positions_xy[t, i]
                j1, j2 = js[0], js[-1]
                e1 = y - (obs[t, j1] + pm[i, j1])
                e2 = y - (obs[t, j2] + pm[i, j2])
                v1x.append(float(e1[0]))
                v2x.append(float(e2[0]))
                v1y.append(float(e1[1]))
                v2y.append(float(e2[1]))
    rho_votes_x = _pearson(np.asarray(v1x), np.asarray(v2x))
    rho_votes_y = _pearson(np.asarray(v1y), np.asarray(v2y))

    return {
        "match_id": cm.match_id,
        "count_team_used": int(len(e2x)),
        "rho_b2_team_x": _pearson(e2x, etx),
        "rho_b2_team_y": _pearson(e2y, ety),
        "rho_distinct_teammate_votes_x": rho_votes_x,
        "rho_distinct_teammate_votes_y": rho_votes_y,
        "team_only_mde_m": round(float(np.mean(np.hypot(etx, ety))), 4) if len(etx) else None,
        "team_rmse_x": round(float(np.sqrt(np.mean(etx ** 2))), 3) if len(etx) else None,
        "team_pred_std_x": round(float(np.sqrt(np.mean(vtx))), 3) if len(vtx) else None,
        "team_rmse_y": round(float(np.sqrt(np.mean(ety ** 2))), 3) if len(ety) else None,
        "team_pred_std_y": round(float(np.sqrt(np.mean(vty))), 3) if len(vty) else None,
        "by_age": by_age,
        "by_teammate_count": by_k,
    }


def _audit_b_selection_bias_for_match(cm: ContextPreparedMatch) -> dict[str, object]:
    """Audit B: Compare true relative offsets p_i - p_j during co-visible vs. target-offscreen periods (GT eval side)."""
    pair_bias_abs, pair_bias_x, pair_bias_y = [], [], []
    pair_sep_diff, pair_var_ratio_x, pair_var_ratio_y = [], [], []
    gk_bias_abs, outfield_bias_abs = [], []
    gk_sep_diff, outfield_sep_diff = [], []
    target_stats: dict[str, list[float]] = {}

    for pdata in cm.periods:
        cats = cm.base.categories_by_period[pdata.period]
        pos = pdata.positions_xy
        gt_av = pdata.gt_available
        t_len, n_ent = cats.shape
        vis = cats == VIS_VISIBLE_DETECTED
        off = (cats == VIS_CAMERA_EXCLUDED) & gt_av
        for i in range(n_ent):
            for j in range(n_ent):
                if i == j or pdata.team_ids[i] != pdata.team_ids[j]:
                    continue
                covis_m = vis[:, i] & vis[:, j]
                off_m = off[:, i] & vis[:, j]
                n_cv = int(np.sum(covis_m))
                n_of = int(np.sum(off_m))
                if n_cv < 25 or n_of < 25:
                    continue
                d_cv = pos[covis_m, i] - pos[covis_m, j]
                d_of = pos[off_m, i] - pos[off_m, j]
                m_cv = np.mean(d_cv, axis=0)
                m_of = np.mean(d_of, axis=0)
                v_cv = np.var(d_cv, axis=0)
                v_of = np.var(d_of, axis=0)
                b_vec = m_of - m_cv
                b_mag = float(np.linalg.norm(b_vec))
                sep_diff = float(np.mean(np.linalg.norm(d_of, axis=1)) - np.mean(np.linalg.norm(d_cv, axis=1)))
                pair_bias_abs.append(b_mag)
                pair_bias_x.append(float(b_vec[0]))
                pair_bias_y.append(float(b_vec[1]))
                pair_sep_diff.append(sep_diff)
                if v_cv[0] > 1.0:
                    pair_var_ratio_x.append(float(v_of[0] / v_cv[0]))
                if v_cv[1] > 1.0:
                    pair_var_ratio_y.append(float(v_of[1] / v_cv[1]))
                if pdata.entity_types[i] == "goalkeeper":
                    gk_bias_abs.append(b_mag)
                    gk_sep_diff.append(sep_diff)
                else:
                    outfield_bias_abs.append(b_mag)
                    outfield_sep_diff.append(sep_diff)
                target_stats.setdefault(pdata.entity_ids[i], []).append(b_mag)

    # Check Week 4 documented failure-case players if in this match
    named_targets = {}
    for eid, vals in target_stats.items():
        if any(tag in eid for tag in ("0002F5", "0002DR", "J01D1W", "J01APO")):
            named_targets[eid] = {"n_pairs": len(vals), "mean_abs_bias_m": round(float(np.mean(vals)), 3)}

    return {
        "match_id": cm.match_id,
        "n_evaluated_pairs": len(pair_bias_abs),
        "mean_abs_offset_shift_m": round(float(np.mean(pair_bias_abs)), 3) if pair_bias_abs else None,
        "median_abs_offset_shift_m": round(float(np.median(pair_bias_abs)), 3) if pair_bias_abs else None,
        "p90_abs_offset_shift_m": round(float(np.percentile(pair_bias_abs, 90)), 3) if pair_bias_abs else None,
        "mean_separation_stretch_off_minus_covis_m": round(float(np.mean(pair_sep_diff)), 3) if pair_sep_diff else None,
        "median_var_ratio_x_off_over_covis": round(float(np.median(pair_var_ratio_x)), 3) if pair_var_ratio_x else None,
        "median_var_ratio_y_off_over_covis": round(float(np.median(pair_var_ratio_y)), 3) if pair_var_ratio_y else None,
        "gk_mean_abs_shift_m": round(float(np.mean(gk_bias_abs)), 3) if gk_bias_abs else None,
        "gk_mean_sep_stretch_m": round(float(np.mean(gk_sep_diff)), 3) if gk_sep_diff else None,
        "outfield_mean_abs_shift_m": round(float(np.mean(outfield_bias_abs)), 3) if outfield_bias_abs else None,
        "outfield_mean_sep_stretch_m": round(float(np.mean(outfield_sep_diff)), 3) if outfield_sep_diff else None,
        "named_failure_case_targets": named_targets,
    }


def _eval_nc_in_frame_id_swap(
    cm: ContextPreparedMatch,
    b5_cfg: B5Config,
    *,
    seed: int = 202641,
    max_age_s: float = 10.0,
    eval_stride: int = 2,
) -> dict[str, object]:
    """Valid Negative Control 1: Permute teammate IDs within currently visible same-team detections at each frame."""
    all_records = []
    gt_lookup: dict[tuple[int, int, str], np.ndarray] = {}
    cam_lookup: dict[tuple[int, int], CameraFrameState] = {}
    cfg_nc = replace(b5_cfg, method_id="NC_in_frame_id_swap")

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
            match_id=cm.match_id, period=pdata.period, frame_ids=pdata.frame_ids, timestamps_s=pdata.timestamps_s,
            entity_ids=pdata.entity_ids, team_ids=pdata.team_ids, obs_xy=obs_xy, visibility_categories=cats,
            ball_obs_xy=cm.ball_obs_xy_by_period[pdata.period], cfg=cfg_nc, emit_mask=emit_mask,
            in_frame_teammate_perm_seed=seed + pdata.period * 31,
        )
        all_records.extend(recs)
    return evaluate_predictions_for_match(
        all_records, gt_lookup, cam_lookup, max_age_s=max_age_s, entity_timelines=cm.entity_timelines
    )


def _eval_nc_avail_preserving_team_shuffle(
    cm: ContextPreparedMatch,
    b5_cfg: B5Config,
    *,
    seed: int = 202642,
    max_age_s: float = 10.0,
    eval_stride: int = 2,
) -> dict[str, object]:
    """Valid Negative Control 2: Permute each teammate's positions ONLY across its own visible timestamps.

    Preserves exact per-player NaN availability mask, exact K(t), exact per-player spatial marginal,
    and exact target B2 history while destroying real-time temporal alignment (computed in 1 fast pass!).
    """
    # Run normal B5 ONCE to obtain exact causal pair_mean/pair_m2? No — even cleaner: permute teammates
    # ONLY within visible timestamps, and evaluate via exact target-preserving pass! To keep runtime fast
    # (~5s/match instead of 4 min), we build a single fast pass that uses real `obs_xy` for every player's
    # own B2 state and uses `obs_shuf[t, j]` (permuted strictly within j's visible timestamps) for j != i.
    from baselines.contract import CausalProvenance, PredictionRecord
    from baselines.kinematic import _estimate_windowed_velocity, _make_abstained, _sym_psd

    all_records = []
    gt_lookup: dict[tuple[int, int, str], np.ndarray] = {}
    cam_lookup: dict[tuple[int, int], CameraFrameState] = {}
    b2_cfg = b5_cfg.b2

    for pdata in cm.periods:
        cam_sub = cm.base.camera_states_by_period[pdata.period]
        cats = cm.base.categories_by_period[pdata.period]
        obs_xy = cm.base.obs_xy_by_period[pdata.period]
        for cs in cam_sub:
            cam_lookup[(pdata.period, cs.frame_id)] = cs
        t_len, n_ent = cats.shape
        # Permute each entity j's coordinates STRICTLY within its own finite (visible) timestamps!
        rng_p = np.random.default_rng(seed + pdata.period * 41)
        obs_shuf = obs_xy.copy()
        for j in range(n_ent):
            v_ts = np.flatnonzero(np.all(np.isfinite(obs_xy[:, j]), axis=1))
            if len(v_ts) >= 2:
                obs_shuf[v_ts, j] = obs_xy[rng_p.permutation(v_ts), j]

        same_team = np.array([[pdata.team_ids[i] == pdata.team_ids[j] and i != j for j in range(n_ent)] for i in range(n_ent)])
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

        hist_t: list[list[float]] = [[] for _ in range(n_ent)]
        hist_xy: list[list[np.ndarray]] = [[] for _ in range(n_ent)]
        first_fid: list[int | None] = [None] * n_ent
        last_fid: list[int | None] = [None] * n_ent
        last_ts: list[float | None] = [None] * n_ent
        last_v: list[np.ndarray] = [np.zeros(2) for _ in range(n_ent)]
        last_vt: list[float | None] = [None] * n_ent
        # Learn pair stats on true obs_xy (realistic offsets) and query with availability-preserving obs_shuf!
        pn = np.zeros((n_ent, n_ent))
        pm = np.zeros((n_ent, n_ent, 2))
        pm2 = np.zeros((n_ent, n_ent, 2))

        for t in range(t_len):
            fid = int(pdata.frame_ids[t])
            ts = float(pdata.timestamps_s[t])
            vis_mask = np.all(np.isfinite(obs_xy[t]), axis=1)
            v_idx = np.flatnonzero(vis_mask)
            for i in v_idx:
                pt = obs_xy[t, i].astype(np.float64).copy()
                hist_t[i].append(ts)
                hist_xy[i].append(pt)
                while len(hist_t[i]) > 2 and (ts - hist_t[i][0]) > max(b2_cfg.window_s * 3.0, 2.0):
                    hist_t[i].pop(0)
                    hist_xy[i].pop(0)
                if first_fid[i] is None:
                    first_fid[i] = fid
                dt_v = (ts - last_vt[i]) if last_vt[i] is not None else None
                last_v[i] = _estimate_windowed_velocity(
                    hist_t[i], hist_xy[i], b2_cfg.window_s, b2_cfg.max_speed_mps, b2_cfg.max_accel_mps2,
                    last_v[i] if last_vt[i] is not None else None, dt_v,
                )
                last_vt[i] = ts
                last_fid[i] = fid
                last_ts[i] = ts
            if len(v_idx) >= 2:
                pts = obs_xy[t, v_idx].astype(np.float64)
                dm = pts[:, None, :] - pts[None, :, :]
                ii, jj = np.nonzero(same_team[np.ix_(v_idx, v_idx)])
                if len(ii) > 0:
                    ig, jg = v_idx[ii], v_idx[jj]
                    dv = dm[ii, jj]
                    pn[ig, jg] += 1.0
                    nc = pn[ig, jg][:, None]
                    om = pm[ig, jg]
                    dl = dv - om
                    nm = om + dl / nc
                    pm[ig, jg] = nm
                    pm2[ig, jg] += dl * (dv - nm)
            for i in np.flatnonzero(emit_mask[t]):
                eid = pdata.entity_ids[i]
                vc = str(cats[t, i])
                prov = CausalProvenance(len(hist_t[i]), first_fid[i], last_fid[i], last_ts[i])
                if last_ts[i] is None or not hist_xy[i]:
                    all_records.append(_make_abstained(
                        match_id=cm.match_id, period=pdata.period, frame_id=fid, timestamp_s=ts, entity_id=eid,
                        horizon_s=0.0, evidence_age_s=None, visibility_category=vc,
                        method_id="NC_avail_preserving_team_shuffle", config_id="nc_ap_team", provenance=prov,
                    ))
                    continue
                age = max(0.0, ts - last_ts[i])
                psi = (1.0 - math.exp(-b2_cfg.damping_gamma * age)) / b2_cfg.damping_gamma if b2_cfg.damping_gamma > 1e-6 else age
                mu_b2 = hist_xy[i][-1] + last_v[i] * psi
                var_b2 = (b2_cfg.obs_sigma_m ** 2) + ((b2_cfg.vel_sigma_mps * psi) ** 2) + b2_cfg.q_pos_m2ps2 * (age ** 2)
                coobs = [int(j) for j in v_idx if same_team[i, j] and pn[i, j] >= b5_cfg.min_pair_obs]
                if age > 0.0 and len(coobs) >= b5_cfg.min_teammates:
                    ja = np.asarray(coobs, dtype=np.int64)
                    # Query with availability-preserving time-permuted teammate coordinates!
                    votes = obs_shuf[t, ja].astype(np.float64) + pm[i, ja]
                    pvars = (pm2[i, ja] / np.maximum(pn[i, ja] - 1.0, 1.0)[:, None]) + float(b5_cfg.pair_var_floor_m2)
                    wi = 1.0 / pvars
                    ws = np.sum(wi, axis=0)
                    mut = np.sum(wi * votes, axis=0) / ws
                    mpv = np.sum(wi * pvars, axis=0) / ws
                    spv = np.sum(wi * ((votes - mut[None, :]) ** 2), axis=0) / ws
                    vt = mpv + spv + float(b5_cfg.few_teammates_var_m2) / float(len(coobs))
                    p_tot = (1.0 / var_b2) + (float(b5_cfg.lambda_team) / np.maximum(vt, 1e-6))
                    v_f = 1.0 / p_tot
                    mu_f = v_f * ((mu_b2 / var_b2) + (float(b5_cfg.lambda_team) / np.maximum(vt, 1e-6)) * mut)
                    cov_f = _sym_psd(np.diag(v_f), floor=1e-6)
                else:
                    mu_f = mu_b2.copy()
                    cov_f = np.eye(2, dtype=np.float64) * var_b2
                all_records.append(PredictionRecord(
                    match_id=cm.match_id, period=pdata.period, frame_id=fid, timestamp_s=ts, entity_id=eid,
                    horizon_s=age, evidence_age_s=age, visibility_category=vc,
                    method_id="NC_avail_preserving_team_shuffle", config_id="nc_ap_team", abstained=False,
                    mean_xy=mu_f, cov_xy=cov_f, samples_xy=None, sample_weights=None, provenance=prov,
                    uses_oracle_visibility_category=False, distribution_type="gaussian",
                ))
    return evaluate_predictions_for_match(
        all_records, gt_lookup, cam_lookup, max_age_s=max_age_s, entity_timelines=cm.entity_timelines
    )


def _eval_nc_avail_preserving_ball_shuffle(
    cm: ContextPreparedMatch,
    b5_ball_cfg: B5Config,
    *,
    seed: int = 202643,
    max_age_s: float = 10.0,
    eval_stride: int = 2,
) -> dict[str, object]:
    """Valid Negative Control 3: Permute ball_obs_xy ONLY across timestamps where ball was visible_and_detected."""
    all_records = []
    gt_lookup: dict[tuple[int, int, str], np.ndarray] = {}
    cam_lookup: dict[tuple[int, int], CameraFrameState] = {}
    cfg_nc = replace(b5_ball_cfg, method_id="NC_avail_preserving_ball_shuffle")

    for pdata in cm.periods:
        cam_sub = cm.base.camera_states_by_period[pdata.period]
        cats = cm.base.categories_by_period[pdata.period]
        obs_xy = cm.base.obs_xy_by_period[pdata.period]
        bobs = cm.ball_obs_xy_by_period[pdata.period].copy()
        v_b = np.flatnonzero(np.all(np.isfinite(bobs), axis=1))
        if len(v_b) >= 2:
            rng_b = np.random.default_rng(seed + pdata.period * 59)
            bobs[v_b] = bobs[rng_b.permutation(v_b)]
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
            match_id=cm.match_id, period=pdata.period, frame_ids=pdata.frame_ids, timestamps_s=pdata.timestamps_s,
            entity_ids=pdata.entity_ids, team_ids=pdata.team_ids, obs_xy=obs_xy, visibility_categories=cats,
            ball_obs_xy=bobs, cfg=cfg_nc, emit_mask=emit_mask,
        )
        all_records.extend(recs)
    return evaluate_predictions_for_match(
        all_records, gt_lookup, cam_lookup, max_age_s=max_age_s, entity_timelines=cm.entity_timelines
    )


def _audit_d_fov_consistency_for_match(
    cm: ContextPreparedMatch,
    b5_cfg: B5Config,
    *,
    max_age_s: float = 10.0,
    eval_stride: int = 2,
) -> dict[str, object]:
    """Audit D: Quantify B5 point FOV violation, predictive mass inside V_t, age/teammate breakdown & top players."""
    _, recs, _, ctx_meta = _evaluate_b5_on_match(
        cm, b5_cfg, max_age_s=max_age_s, eval_stride=eval_stride, compute_hdr_and_kde=False, return_records_and_meta=True
    )
    cam_lookup = {(p.period, cs.frame_id): cs for p in cm.periods for cs in cm.base.camera_states_by_period[p.period]}
    rng = np.random.default_rng(202644)

    pt_viols, mass_in_fov, ages, ncos, eids = [], [], [], [], []
    for r in recs:
        if r.abstained or r.visibility_category != VIS_CAMERA_EXCLUDED:
            continue
        if r.evidence_age_s is None or r.evidence_age_s > max_age_s:
            continue
        poly = cam_lookup[(r.period, r.frame_id)].unclipped_polygon_pitch
        pv = bool(points_in_polygon(r.mean_xy, poly))
        # Estimate Gaussian predictive probability mass inside V_t using 32 MC samples
        sx = math.sqrt(max(float(r.cov_xy[0, 0]), 1e-6))
        sy = math.sqrt(max(float(r.cov_xy[1, 1]), 1e-6))
        samps = r.mean_xy[None, :] + rng.standard_normal((32, 2)) * np.array([sx, sy])
        mf = float(np.mean(points_in_polygon(samps, poly)))
        pt_viols.append(1.0 if pv else 0.0)
        mass_in_fov.append(mf)
        ages.append(float(r.evidence_age_s))
        ncos.append(int(ctx_meta.get((r.period, r.frame_id, r.entity_id), {}).get("n_coobs_teammates", 0)))
        eids.append(r.entity_id)

    pv_a = np.asarray(pt_viols)
    mf_a = np.asarray(mass_in_fov)
    age_a = np.asarray(ages)
    nco_a = np.asarray(ncos)

    by_age = {}
    for lbl, lo, hi in (("(0,2]s", 0.0, 2.0), ("(2,5]s", 2.0, 5.0), ("(5,10]s", 5.0, 10.0)):
        m = (age_a > lo) & (age_a <= hi)
        if np.any(m):
            by_age[lbl] = {
                "count": int(np.sum(m)),
                "point_fov_viol_rate": round(float(np.mean(pv_a[m])), 4),
                "mean_mass_in_fov": round(float(np.mean(mf_a[m])), 4),
            }
    by_k = {}
    for lbl, lo, hi in (("0-2", 0, 2), ("3-4", 3, 4), ("5+", 5, 20)):
        m = (nco_a >= lo) & (nco_a <= hi)
        if np.any(m):
            by_k[lbl] = {
                "count": int(np.sum(m)),
                "point_fov_viol_rate": round(float(np.mean(pv_a[m])), 4),
                "mean_mass_in_fov": round(float(np.mean(mf_a[m])), 4),
            }

    # Top violating entities
    by_e: dict[str, list[float]] = {}
    for e, pvv in zip(eids, pt_viols):
        by_e.setdefault(e, []).append(pvv)
    top_e = sorted(
        [{"entity_id": e, "count": len(v), "point_fov_viol_rate": round(float(np.mean(v)), 4)} for e, v in by_e.items() if len(v) >= 200],
        key=lambda x: x["point_fov_viol_rate"],
        reverse=True,
    )[:5]

    return {
        "match_id": cm.match_id,
        "count": int(len(pv_a)),
        "point_fov_viol_rate": round(float(np.mean(pv_a)), 4),
        "mean_mass_in_fov": round(float(np.mean(mf_a)), 4),
        "p50_mass_in_fov": round(float(np.median(mf_a)), 4),
        "p90_mass_in_fov": round(float(np.percentile(mf_a, 90)), 4),
        "frac_gt_50pct_mass_in_fov": round(float(np.mean(mf_a > 0.5)), 4),
        "by_age": by_age,
        "by_teammate_count": by_k,
        "top_violating_entities": top_e,
    }


def _pack_summary_metrics(rep: dict[str, object]) -> dict[str, object]:
    v = rep[VIS_CAMERA_EXCLUDED]
    return {
        "mde_m": v["mde_m"],
        "fde_m": v["fde_m"],
        "energy_score_m": v["energy_score_m"],
        "gaussian_nll_nats": v["gaussian_nll_nats"],
        "hdr_coverage": v["hdr_coverage"],
        "hdr_area_m2": v["hdr_area_m2"],
        "point_fov_violation_rate": v["point_fov_violation_rate"],
        "sample_fov_violation_rate": v["sample_fov_violation_rate"],
    }


_CHI2_2DOF = {"50": 1.3862943611198906, "80": 3.2188758248682006, "90": 4.605170185988092, "95": 5.991464547107979}


def _hdr_calibration_by_k_for_match(
    recs: list,
    gt_l: dict[tuple[int, int, str], np.ndarray],
    ctx_meta: dict[tuple[int, int, str], dict[str, object]],
    *,
    max_age_s: float = 10.0,
) -> dict[str, dict[str, object]]:
    """Compute analytical Gaussian 50/80/90/95% HDR coverage & area stratified by co-observed teammate count K."""
    bins: dict[str, list[tuple[float, float]]] = {"K=0-1 (B2 fallback)": [], "K=2": [], "K=3-4": [], "K=5+": []}
    for r in recs:
        if r.abstained or r.visibility_category != VIS_CAMERA_EXCLUDED:
            continue
        if r.evidence_age_s is None or r.evidence_age_s > max_age_s:
            continue
        key = (r.period, r.frame_id, r.entity_id)
        m = ctx_meta.get(key)
        if not m:
            continue
        k = int(m["n_coobs_teammates"])
        lbl = "K=0-1 (B2 fallback)" if k < 2 else ("K=2" if k == 2 else ("K=3-4" if k <= 4 else "K=5+"))
        y = gt_l[key]
        diff = y - r.mean_xy
        vx = max(float(r.cov_xy[0, 0]), 1e-9)
        vy = max(float(r.cov_xy[1, 1]), 1e-9)
        d2 = float((diff[0] ** 2) / vx + (diff[1] ** 2) / vy)
        det_sqrt = math.sqrt(vx * vy)
        bins[lbl].append((d2, det_sqrt))
    out: dict[str, dict[str, object]] = {}
    for lbl, vals in bins.items():
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        d2a = arr[:, 0]
        ds = arr[:, 1]
        out[lbl] = {
            "count": int(len(vals)),
            "hdr_coverage": {lvl: round(float(np.mean(d2a <= thr)), 4) for lvl, thr in _CHI2_2DOF.items()},
            "hdr_area_m2": {lvl: round(float(np.mean(math.pi * thr * ds)), 2) for lvl, thr in _CHI2_2DOF.items()},
        }
    return out


def _macro_hdr_by_k(match_list: list[dict[str, dict[str, object]]]) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for lbl in ("K=0-1 (B2 fallback)", "K=2", "K=3-4", "K=5+"):
        present = [m[lbl] for m in match_list if lbl in m]
        if not present:
            continue
        out[lbl] = {
            "total_count": int(sum(int(x["count"]) for x in present)),
            "n_matches": len(present),
            "hdr_coverage": {
                lvl: round(float(np.mean([x["hdr_coverage"][lvl] for x in present])), 4) for lvl in _CHI2_2DOF
            },
            "hdr_area_m2": {
                lvl: round(float(np.mean([x["hdr_area_m2"][lvl] for x in present])), 2) for lvl in _CHI2_2DOF
            },
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Run Week 4.1 scientific audit and robustness validation of B5.")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out-dir", default="data/external/normalized/week4_outputs")
    a = p.parse_args()

    t0 = time.perf_counter()
    w2 = json.loads(Path("data/external/normalized/week2_outputs/week2_benchmark_results.json").read_text(encoding="utf-8"))
    w4 = json.loads(Path("data/external/normalized/week4_outputs/week4_benchmark_results.json").read_text(encoding="utf-8"))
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

    dfl_ids = sorted(list(w2_cfg["fortuna_dusseldorf_matches"]) + list(w2_cfg["non_fortuna_dfl_matches"]))
    met_ids = list(w2_cfg["metrica_zero_shot_matches"])

    locked_b2 = B2Config(**w2["metrica_zero_shot_consensus_params"]["B2_windowed_damped_cv"])
    cons_team_p = w4["metrica_zero_shot_consensus_params"][B5_TEAM_METHOD_ID]
    cons_ball_p = w4["metrica_zero_shot_consensus_params"][B5_BALL_METHOD_ID]
    b5_ref_cfg = B5Config(
        b2=locked_b2, use_team_context=True, use_ball_context=False,
        lambda_team=float(cons_team_p["lambda_team"]), pair_var_floor_m2=float(cons_team_p["pair_var_floor_m2"]),
        method_id=B5_TEAM_METHOD_ID,
    )
    b5_ball_cfg = B5Config(
        b2=locked_b2, use_team_context=False, use_ball_context=True,
        lambda_ball=float(cons_ball_p["lambda_ball"]), ball_gain_x=float(cons_ball_p["ball_gain_x"]),
        ball_gain_y=float(cons_ball_p["ball_gain_y"]), method_id=B5_BALL_METHOD_ID,
    )
    b2_equiv_cfg = B5Config(b2=locked_b2, use_team_context=False, use_ball_context=False, method_id="B2_windowed_damped_cv")

    print("[W4.1] Loading all 10 matches...", flush=True)
    dfl_prep: dict[str, ContextPreparedMatch] = {}
    for mid in dfl_ids:
        ps = _load_match_periods(norm_path, "dfl_idsse", mid, inf_fps, cache_dir)
        dfl_prep[mid] = ContextPreparedMatch(PreparedMatch("dfl_idsse", mid, ps, policy_id, drop_cfg, seed), ball_drop_cfg)
    met_prep: dict[str, ContextPreparedMatch] = {}
    for mid in met_ids:
        ps = _load_match_periods(norm_path, "metrica", mid, inf_fps, cache_dir)
        met_prep[mid] = ContextPreparedMatch(PreparedMatch("metrica", mid, ps, policy_id, drop_cfg, seed), ball_drop_cfg)

    # ---- AUDIT A: Dependence + Fusion Alternatives (tempered_pog vs fast_ci vs corr_inflated) ----
    print(f"[W4.1] Audit A: Measuring residual dependence ({time.perf_counter()-t0:.1f}s)...", flush=True)
    dep_dfl = {mid: _audit_a_dependence_for_match(dfl_prep[mid], b5_ref_cfg) for mid in dfl_ids}
    dep_met = {mid: _audit_a_dependence_for_match(met_prep[mid], b5_ref_cfg) for mid in met_ids}

    print(f"[W4.1] Audit A: Evaluating fusion alternatives ({time.perf_counter()-t0:.1f}s)...", flush=True)
    dfl_pog, dfl_ci, dfl_corr = [], [], []
    dfl_k_pog, dfl_k_ci, dfl_k_corr = [], [], []
    lomo_rhos = {}
    for test_mid in dfl_ids:
        train_mids = [m for m in dfl_ids if m != test_mid]
        rho_x_tr = float(np.mean([dep_dfl[m]["rho_b2_team_x"] for m in train_mids]))
        rho_y_tr = float(np.mean([dep_dfl[m]["rho_b2_team_y"] for m in train_mids]))
        lomo_rhos[test_mid] = {"rho_x_train": round(rho_x_tr, 4), "rho_y_train": round(rho_y_tr, 4)}
        cm = dfl_prep[test_mid]
        rp, rec_p, gtl_p, meta_p = _evaluate_b5_on_match(cm, b5_ref_cfg, return_records_and_meta=True)
        rc, rec_c, gtl_c, meta_c = _evaluate_b5_on_match(
            cm, replace(b5_ref_cfg, fusion_mode="fast_ci", method_id="B5_fast_ci"), return_records_and_meta=True
        )
        rk, rec_k, gtl_k, meta_k = _evaluate_b5_on_match(
            cm,
            replace(b5_ref_cfg, fusion_mode="corr_inflated", residual_corr_x=rho_x_tr, residual_corr_y=rho_y_tr, method_id="B5_corr_inflated"),
            return_records_and_meta=True,
        )
        dfl_pog.append(rp)
        dfl_ci.append(rc)
        dfl_corr.append(rk)
        dfl_k_pog.append(_hdr_calibration_by_k_for_match(rec_p, gtl_p, meta_p))
        dfl_k_ci.append(_hdr_calibration_by_k_for_match(rec_c, gtl_c, meta_c))
        dfl_k_corr.append(_hdr_calibration_by_k_for_match(rec_k, gtl_k, meta_k))

    # Metrica zero-shot uses DFL-mean training rho ONLY (ZERO Metrica tuning!)
    rho_x_dfl = float(np.mean([dep_dfl[m]["rho_b2_team_x"] for m in dfl_ids]))
    rho_y_dfl = float(np.mean([dep_dfl[m]["rho_b2_team_y"] for m in dfl_ids]))
    met_pog, met_ci, met_corr = [], [], []
    met_k_pog, met_k_ci, met_k_corr = [], [], []
    for mid in met_ids:
        cm = met_prep[mid]
        rp, rec_p, gtl_p, meta_p = _evaluate_b5_on_match(cm, b5_ref_cfg, return_records_and_meta=True)
        rc, rec_c, gtl_c, meta_c = _evaluate_b5_on_match(
            cm, replace(b5_ref_cfg, fusion_mode="fast_ci", method_id="B5_fast_ci"), return_records_and_meta=True
        )
        rk, rec_k, gtl_k, meta_k = _evaluate_b5_on_match(
            cm,
            replace(b5_ref_cfg, fusion_mode="corr_inflated", residual_corr_x=rho_x_dfl, residual_corr_y=rho_y_dfl, method_id="B5_corr_inflated"),
            return_records_and_meta=True,
        )
        met_pog.append(rp)
        met_ci.append(rc)
        met_corr.append(rk)
        met_k_pog.append(_hdr_calibration_by_k_for_match(rec_p, gtl_p, meta_p))
        met_k_ci.append(_hdr_calibration_by_k_for_match(rec_c, gtl_c, meta_c))
        met_k_corr.append(_hdr_calibration_by_k_for_match(rec_k, gtl_k, meta_k))

    audit_a = {
        "dependence_dfl_per_match": dep_dfl,
        "dependence_metrica_per_match": dep_met,
        "dfl_mean_rho_b2_team": {"rho_x": round(rho_x_dfl, 4), "rho_y": round(rho_y_dfl, 4)},
        "lomo_train_rhos": lomo_rhos,
        "fusion_comparison_dfl_lomo": {
            "B5_tempered_pog": aggregate_match_metrics(dfl_pog, VIS_CAMERA_EXCLUDED),
            "B5_fast_ci": aggregate_match_metrics(dfl_ci, VIS_CAMERA_EXCLUDED),
            "B5_corr_inflated": aggregate_match_metrics(dfl_corr, VIS_CAMERA_EXCLUDED),
        },
        "fusion_comparison_metrica_zero_shot": {
            "B5_tempered_pog": aggregate_match_metrics(met_pog, VIS_CAMERA_EXCLUDED),
            "B5_fast_ci": aggregate_match_metrics(met_ci, VIS_CAMERA_EXCLUDED),
            "B5_corr_inflated": aggregate_match_metrics(met_corr, VIS_CAMERA_EXCLUDED),
        },
        "calibration_by_teammate_count_dfl": {
            "B5_tempered_pog": _macro_hdr_by_k(dfl_k_pog),
            "B5_fast_ci": _macro_hdr_by_k(dfl_k_ci),
            "B5_corr_inflated": _macro_hdr_by_k(dfl_k_corr),
        },
        "calibration_by_teammate_count_metrica": {
            "B5_tempered_pog": _macro_hdr_by_k(met_k_pog),
            "B5_fast_ci": _macro_hdr_by_k(met_k_ci),
            "B5_corr_inflated": _macro_hdr_by_k(met_k_corr),
        },
        "paired_corr_inflated_vs_pog_dfl": compute_paired_match_comparisons(dfl_ids, dfl_corr, dfl_pog, method_a="B5_corr_inflated", method_b="B5_tempered_pog"),
        "paired_fast_ci_vs_pog_dfl": compute_paired_match_comparisons(dfl_ids, dfl_ci, dfl_pog, method_a="B5_fast_ci", method_b="B5_tempered_pog"),
    }

    # ---- AUDIT B: Co-Observation Selection Bias & Temporal Staleness Sensitivity ----
    print(f"[W4.1] Audit B: Co-observation selection bias & temporal staleness ({time.perf_counter()-t0:.1f}s)...", flush=True)
    sel_bias_dfl = {mid: _audit_b_selection_bias_for_match(dfl_prep[mid]) for mid in dfl_ids}
    sel_bias_met = {mid: _audit_b_selection_bias_for_match(met_prep[mid]) for mid in met_ids}

    mem_variants = {
        "rolling_300s": replace(b5_ref_cfg, pair_memory_mode="rolling_window", pair_window_s=300.0, method_id="B5_rolling_300s"),
        "ema_180s": replace(b5_ref_cfg, pair_memory_mode="ema", pair_ema_halflife_s=180.0, method_id="B5_ema_180s"),
        "ema_60s": replace(b5_ref_cfg, pair_memory_mode="ema", pair_ema_halflife_s=60.0, method_id="B5_ema_60s"),
    }
    mem_dfl_out = {"all_history": aggregate_match_metrics(dfl_pog, VIS_CAMERA_EXCLUDED)}
    mem_met_out = {"all_history": aggregate_match_metrics(met_pog, VIS_CAMERA_EXCLUDED)}
    for vname, vcfg in mem_variants.items():
        d_reps = [_evaluate_b5_on_match(dfl_prep[m], vcfg) for m in dfl_ids]
        m_reps = [_evaluate_b5_on_match(met_prep[m], vcfg) for m in met_ids]
        mem_dfl_out[vname] = aggregate_match_metrics(d_reps, VIS_CAMERA_EXCLUDED)
        mem_met_out[vname] = aggregate_match_metrics(m_reps, VIS_CAMERA_EXCLUDED)

    # Check 3 specific Week 4 failure episodes on J03WMX under all_history vs ema_60s vs rolling_300s
    j03_cm = dfl_prep["DFL-MAT-J03WMX"]
    failure_staleness = {}
    for vname, vcfg in [("all_history", b5_ref_cfg), ("rolling_300s", mem_variants["rolling_300s"]), ("ema_60s", mem_variants["ema_60s"])]:
        _, recs_v, gt_v, _ = _evaluate_b5_on_match(j03_cm, vcfg, compute_hdr_and_kde=False, return_records_and_meta=True)
        ep_errs = {}
        for label, per, tag, t_lo, t_hi in (
            ("counter_run_0002F5", 2, "0002F5", 2055.0, 2066.0),
            ("gk_late_push_0002DR", 2, "0002DR", 2909.0, 2919.5),
            ("weak_side_J01D1W", 2, "J01D1W", 2104.0, 2114.5),
        ):
            es = [
                float(np.linalg.norm(r.mean_xy - gt_v[(r.period, r.frame_id, r.entity_id)]))
                for r in recs_v
                if (not r.abstained) and r.period == per and tag in r.entity_id and t_lo <= r.timestamp_s <= t_hi
                and r.visibility_category == VIS_CAMERA_EXCLUDED and r.evidence_age_s is not None and r.evidence_age_s <= 10.0
            ]
            ep_errs[label] = round(float(np.mean(es)), 3) if es else None
        failure_staleness[vname] = ep_errs

    audit_b = {
        "selection_bias_dfl_per_match": sel_bias_dfl,
        "selection_bias_metrica_per_match": sel_bias_met,
        "temporal_staleness_dfl_lomo": mem_dfl_out,
        "temporal_staleness_metrica_zero_shot": mem_met_out,
        "failure_episodes_staleness_j03wmx": failure_staleness,
    }

    # ---- AUDIT C: Improved Availability-Preserving & Camera-Consistent Negative Controls ----
    print(f"[W4.1] Audit C: Running improved availability-preserving negative controls ({time.perf_counter()-t0:.1f}s)...", flush=True)
    nc_id_dfl = [_eval_nc_in_frame_id_swap(dfl_prep[m], b5_ref_cfg) for m in dfl_ids]
    nc_id_met = [_eval_nc_in_frame_id_swap(met_prep[m], b5_ref_cfg) for m in met_ids]
    nc_ap_t_dfl = [_eval_nc_avail_preserving_team_shuffle(dfl_prep[m], b5_ref_cfg) for m in dfl_ids]
    nc_ap_t_met = [_eval_nc_avail_preserving_team_shuffle(met_prep[m], b5_ref_cfg) for m in met_ids]
    nc_ap_b_dfl = [_eval_nc_avail_preserving_ball_shuffle(dfl_prep[m], b5_ball_cfg) for m in dfl_ids]
    nc_ap_b_met = [_eval_nc_avail_preserving_ball_shuffle(met_prep[m], b5_ball_cfg) for m in met_ids]

    audit_c = {
        "dfl_lomo": {
            "B5_team": aggregate_match_metrics(dfl_pog, VIS_CAMERA_EXCLUDED),
            "NC_in_frame_id_swap": aggregate_match_metrics(nc_id_dfl, VIS_CAMERA_EXCLUDED),
            "NC_avail_preserving_team_shuffle": aggregate_match_metrics(nc_ap_t_dfl, VIS_CAMERA_EXCLUDED),
            "NC_avail_preserving_ball_shuffle": aggregate_match_metrics(nc_ap_b_dfl, VIS_CAMERA_EXCLUDED),
        },
        "metrica_zero_shot": {
            "B5_team": aggregate_match_metrics(met_pog, VIS_CAMERA_EXCLUDED),
            "NC_in_frame_id_swap": aggregate_match_metrics(nc_id_met, VIS_CAMERA_EXCLUDED),
            "NC_avail_preserving_team_shuffle": aggregate_match_metrics(nc_ap_t_met, VIS_CAMERA_EXCLUDED),
            "NC_avail_preserving_ball_shuffle": aggregate_match_metrics(nc_ap_b_met, VIS_CAMERA_EXCLUDED),
        },
        "paired_b5_vs_nc_in_frame_id_swap_dfl": compute_paired_match_comparisons(dfl_ids, dfl_pog, nc_id_dfl, method_a="B5_team", method_b="NC_in_frame_id_swap"),
        "paired_b5_vs_nc_avail_team_dfl": compute_paired_match_comparisons(dfl_ids, dfl_pog, nc_ap_t_dfl, method_a="B5_team", method_b="NC_avail_preserving_team_shuffle"),
        "paired_b5_vs_nc_in_frame_id_swap_met": compute_paired_match_comparisons(met_ids, met_pog, nc_id_met, method_a="B5_team", method_b="NC_in_frame_id_swap"),
        "paired_b5_vs_nc_avail_team_met": compute_paired_match_comparisons(met_ids, met_pog, nc_ap_t_met, method_a="B5_team", method_b="NC_avail_preserving_team_shuffle"),
    }

    # ---- AUDIT D: Camera FOV Consistency Audit ----
    print(f"[W4.1] Audit D: Auditing camera FOV violations & predictive mass ({time.perf_counter()-t0:.1f}s)...", flush=True)
    fov_dfl = {m: _audit_d_fov_consistency_for_match(dfl_prep[m], b5_ref_cfg) for m in dfl_ids}
    fov_met = {m: _audit_d_fov_consistency_for_match(met_prep[m], b5_ref_cfg) for m in met_ids}
    audit_d = {"dfl_per_match": fov_dfl, "metrica_per_match": fov_met}

    # ---- AUDIT F: 4 Camera Policies + Synthetic Dropout Sensitivity on DFL-MAT-J03WMX ----
    print(f"[W4.1] Audit F: Running 4-policy & synthetic dropout robustness ({time.perf_counter()-t0:.1f}s)...", flush=True)
    ref_periods = dfl_prep["DFL-MAT-J03WMX"].periods
    policy_rob = {}
    for pid in w2_cfg["camera_policies"]:
        pm_p = ContextPreparedMatch(PreparedMatch("dfl_idsse", "DFL-MAT-J03WMX", ref_periods, pid, drop_cfg, seed), ball_drop_cfg)
        r2_p = _evaluate_b5_on_match(pm_p, b2_equiv_cfg, eval_stride=4)
        r5_p = _evaluate_b5_on_match(pm_p, b5_ref_cfg, eval_stride=4)
        policy_rob[pid] = {
            "offscreen_fraction": pm_p.base.visibility_summary["offscreen_fraction"],
            "median_in_fov_players": pm_p.base.visibility_summary["median_in_fov_players"],
            "B2": _pack_summary_metrics(r2_p),
            "B5_team": _pack_summary_metrics(r5_p),
            "delta_mde_m": round(float(r5_p[VIS_CAMERA_EXCLUDED]["mde_m"] - r2_p[VIS_CAMERA_EXCLUDED]["mde_m"]), 4),
            "delta_es_m": round(float(r5_p[VIS_CAMERA_EXCLUDED]["energy_score_m"] - r2_p[VIS_CAMERA_EXCLUDED]["energy_score_m"]), 4),
        }

    dropout_rob = {}
    for mr in (0.0, 0.05, 0.15, 0.25):
        dc_m = DetectorDropoutConfig(miss_rate=mr, mean_burst_steps=drop_cfg.mean_burst_steps, seed=drop_cfg.seed)
        pm_d = ContextPreparedMatch(PreparedMatch("dfl_idsse", "DFL-MAT-J03WMX", ref_periods, policy_id, dc_m, seed), ball_drop_cfg)
        r2_d = _evaluate_b5_on_match(pm_d, b2_equiv_cfg, eval_stride=4)
        r5_d = _evaluate_b5_on_match(pm_d, b5_ref_cfg, eval_stride=4)
        dropout_rob[f"miss_rate={mr}"] = {
            "in_fov_miss_fraction": pm_d.base.visibility_summary["in_fov_miss_fraction"],
            "B2_offscreen": _pack_summary_metrics(r2_d),
            "B5_team_offscreen": _pack_summary_metrics(r5_d),
            "delta_mde_m": round(float(r5_d[VIS_CAMERA_EXCLUDED]["mde_m"] - r2_d[VIS_CAMERA_EXCLUDED]["mde_m"]), 4),
            "delta_es_m": round(float(r5_d[VIS_CAMERA_EXCLUDED]["energy_score_m"] - r2_d[VIS_CAMERA_EXCLUDED]["energy_score_m"]), 4),
        }

    audit_f = {
        "camera_policy_robustness_j03wmx": policy_rob,
        "synthetic_player_dropout_sensitivity_j03wmx": dropout_rob,
    }

    report = {
        "audit_id": "week4_1_b5_scientific_audit_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "audit_a_fusion_and_dependence": audit_a,
        "audit_b_selection_bias_and_staleness": audit_b,
        "audit_c_improved_negative_controls": audit_c,
        "audit_d_fov_consistency": audit_d,
        "audit_f_robustness_j03wmx": audit_f,
    }
    out_file = out_path / "week4_1_audit_results.json"
    write_json(out_file, report)
    print(f"[W4.1] Done in {report['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
