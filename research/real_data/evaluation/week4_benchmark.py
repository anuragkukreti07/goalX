"""Week 4 evaluation harness: Causal context-aware off-screen estimation (B5) vs. locked B2/B3/B4.

Protocol (strictly locked to Week 2/3):
- Primary: 7-fold DFL Leave-One-Match-Out (B5 hyperparameters tuned ONLY on 6 training matches per fold
  minimizing match-mean Energy Score; locked Week 2 B2/B3/B4 parameters untouched).
- Secondary: Fortuna Düsseldorf grouped sensitivity (both disjoint directions).
- External: Metrica Sports 3-match zero-shot (DFL LOMO consensus B5 parameters; ZERO Metrica tuning).
- Negative controls: temporally shuffled teammates (`NC_shuffled_team`) and temporally shuffled ball
  (`NC_shuffled_ball`) with identical target player observations so only contextual alignment is destroyed.
- Contextual strata: ball observable vs. unavailable, strong vs. moderate vs. weak co-observed teammate
  visibility, evidence-age bands, horizons, and retrospective near-ball (<= 25 m) vs. far-from-ball (> 25 m).
- Failure-case analysis: Week 2 transition-sprint episode + largest B5 error & worst B5-vs-B2 regressions.

Writes compact JSON summary to Git-ignored `data/external/normalized/week4_outputs/week4_benchmark_results.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.context import (
    B5Config,
    B5_BALL_METHOD_ID,
    B5_COMBINED_METHOD_ID,
    B5_TEAM_METHOD_ID,
    run_b5_context_aware,
)
from baselines.kinematic import B2Config, B4_METHOD_ID
from evaluation.week2_benchmark import PreparedMatch, _load_match_periods
from evaluation.week2_metrics import (
    _batch_gaussian_metrics,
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
    simulate_ball_observations,
)

NC_SHUFFLED_TEAM_ID = "NC_shuffled_team"
NC_SHUFFLED_BALL_ID = "NC_shuffled_ball"


class ContextPreparedMatch:
    """Wraps a locked `PreparedMatch` with strictly camera-masked ball observations (zero mutation of player vis)."""

    def __init__(self, base: PreparedMatch, ball_drop_cfg: DetectorDropoutConfig) -> None:
        self.base = base
        self.dataset = base.dataset
        self.match_id = base.match_id
        self.periods = base.periods
        self.policy_id = base.policy_id
        self.seed = base.seed
        self.ball_drop_cfg = ball_drop_cfg
        self.ball_cats_by_period: dict[int, np.ndarray] = {}
        self.ball_obs_xy_by_period: dict[int, np.ndarray] = {}
        self.ball_gt_xy_by_period: dict[int, np.ndarray] = {}
        self.ball_gt_avail_by_period: dict[int, np.ndarray] = {}
        self.entity_timelines: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}

        tot_b = in_fov_b = obs_b = out_fov_b = miss_b = unk_b = 0
        for pdata in base.periods:
            cam_sub = base.camera_states_by_period[pdata.period]
            b_xy = pdata.ball_xy_full[pdata.sample_indices_in_full]
            b_av = pdata.ball_observed_full[pdata.sample_indices_in_full]
            p_drop = DetectorDropoutConfig(
                miss_rate=ball_drop_cfg.miss_rate,
                mean_burst_steps=ball_drop_cfg.mean_burst_steps,
                seed=ball_drop_cfg.seed + pdata.period * 13,
            )
            bcats, bobs = simulate_ball_observations(b_xy, b_av, cam_sub, dropout_cfg=p_drop)
            self.ball_cats_by_period[pdata.period] = bcats
            self.ball_obs_xy_by_period[pdata.period] = bobs
            self.ball_gt_xy_by_period[pdata.period] = b_xy
            self.ball_gt_avail_by_period[pdata.period] = b_av

            tot_b += len(bcats)
            obs_b += int(np.sum(bcats == "visible_and_detected"))
            miss_b += int(np.sum(bcats == VIS_IN_FOV_DETECTOR_MISS))
            out_fov_b += int(np.sum(bcats == VIS_CAMERA_EXCLUDED))
            unk_b += int(np.sum(bcats == "unknown_or_unavailable"))
            in_fov_b += int(np.sum((bcats == "visible_and_detected") | (bcats == VIS_IN_FOV_DETECTOR_MISS)))

            cats_p = base.categories_by_period[pdata.period]
            p_end_ts = float(pdata.timestamps_s[-1])
            for i in range(len(pdata.entity_ids)):
                avail_idx = np.flatnonzero(pdata.gt_available[:, i])
                if len(avail_idx) < 5:
                    continue
                s_i, e_i = int(avail_idx[0]), int(avail_idx[-1]) + 1
                self.entity_timelines[(pdata.period, pdata.entity_ids[i])] = (
                    pdata.timestamps_s[s_i:e_i],
                    cats_p[s_i:e_i, i],
                    pdata.gt_available[s_i:e_i, i],
                    p_end_ts,
                )

        self.ball_observability_summary = {
            "total_5hz_frames": tot_b,
            "ball_visible_and_detected_rate": round(obs_b / max(tot_b, 1), 4),
            "ball_in_fov_detector_miss_rate": round(miss_b / max(tot_b, 1), 4),
            "ball_camera_excluded_rate": round(out_fov_b / max(tot_b, 1), 4),
            "ball_source_unavailable_rate": round(unk_b / max(tot_b, 1), 4),
        }


def _evaluate_b5_on_match(
    cm: ContextPreparedMatch,
    b5_cfg: B5Config,
    *,
    horizons_s: tuple[float, ...] = (0.4, 1.0, 2.0, 3.0, 5.0, 8.0),
    horizon_tol_s: float = 0.2,
    max_age_s: float = 10.0,
    eval_stride: int = 2,
    compute_hdr_and_kde: bool = True,
    shuffle_team_seed: int | None = None,
    shuffle_ball_seed: int | None = None,
    return_records_and_meta: bool = False,
):
    """Run B5 (or a negative control) across all periods of a match using exact Week 2/3 evaluation harness."""
    all_records = []
    gt_lookup: dict[tuple[int, int, str], np.ndarray] = {}
    cam_lookup: dict[tuple[int, int], CameraFrameState] = {}
    ctx_meta: dict[tuple[int, int, str], dict[str, object]] = {}

    for pdata in cm.periods:
        cam_sub = cm.base.camera_states_by_period[pdata.period]
        cats = cm.base.categories_by_period[pdata.period]
        obs_xy = cm.base.obs_xy_by_period[pdata.period]
        ball_obs = cm.ball_obs_xy_by_period[pdata.period]
        for cs in cam_sub:
            cam_lookup[(pdata.period, cs.frame_id)] = cs

        t_len, n_ent = cats.shape
        # Match Week 2's exact active-stint and eval_stride=2 emission mask per entity!
        emit_mask = np.zeros((t_len, n_ent), dtype=bool)
        for i in range(n_ent):
            avail_idx = np.flatnonzero(pdata.gt_available[:, i])
            if len(avail_idx) < 5:
                continue
            s_i, e_i = int(avail_idx[0]), int(avail_idx[-1]) + 1
            local_mask = np.zeros(e_i - s_i, dtype=bool)
            local_mask[::eval_stride] = True
            local_mask &= pdata.gt_available[s_i:e_i, i] & (
                (cats[s_i:e_i, i] == VIS_CAMERA_EXCLUDED) | (cats[s_i:e_i, i] == VIS_IN_FOV_DETECTOR_MISS)
            )
            emit_mask[s_i:e_i, i] = local_mask
            for loc_idx in np.flatnonzero(local_mask):
                t_g = s_i + int(loc_idx)
                gt_lookup[(pdata.period, int(pdata.frame_ids[t_g]), pdata.entity_ids[i])] = pdata.positions_xy[t_g, i]

        ball_in = ball_obs
        if shuffle_ball_seed is not None:
            rng_sb = np.random.default_rng(shuffle_ball_seed + pdata.period * 97)
            perm = rng_sb.permutation(t_len)
            ball_in = ball_obs[perm]

        if shuffle_team_seed is None:
            recs = run_b5_context_aware(
                match_id=cm.match_id,
                period=pdata.period,
                frame_ids=pdata.frame_ids,
                timestamps_s=pdata.timestamps_s,
                entity_ids=pdata.entity_ids,
                team_ids=pdata.team_ids,
                obs_xy=obs_xy,
                visibility_categories=cats,
                ball_obs_xy=ball_in,
                cfg=b5_cfg,
                emit_mask=emit_mask,
                context_meta_out=ctx_meta if return_records_and_meta else None,
            )
            all_records.extend(recs)
        else:
            # Strict Negative Control: permute ONLY other players' observations across time while preserving
            # each target player's own true causal observations so the B2 kinematic branch is 100% identical!
            rng_st = np.random.default_rng(shuffle_team_seed + pdata.period * 53)
            perm = rng_st.permutation(t_len)
            obs_perm = obs_xy[perm]
            for i in range(n_ent):
                if not np.any(emit_mask[:, i]):
                    continue
                obs_mix = obs_perm.copy()
                obs_mix[:, i, :] = obs_xy[:, i, :]  # target's own causal obs untouched!
                emit_i = np.zeros_like(emit_mask)
                emit_i[:, i] = emit_mask[:, i]
                recs_i = run_b5_context_aware(
                    match_id=cm.match_id,
                    period=pdata.period,
                    frame_ids=pdata.frame_ids,
                    timestamps_s=pdata.timestamps_s,
                    entity_ids=pdata.entity_ids,
                    team_ids=pdata.team_ids,
                    obs_xy=obs_mix,
                    visibility_categories=cats,
                    ball_obs_xy=ball_in,
                    cfg=b5_cfg,
                    emit_mask=emit_i,
                )
                all_records.extend(recs_i)

    res = evaluate_predictions_for_match(
        all_records,
        gt_lookup,
        cam_lookup,
        horizons_s=horizons_s,
        horizon_tol_s=horizon_tol_s,
        max_age_s=max_age_s,
        compute_hdr_and_kde=compute_hdr_and_kde,
        entity_timelines=cm.entity_timelines,
    )
    if return_records_and_meta:
        return res, all_records, gt_lookup, ctx_meta
    return res


def _tune_b5_on_train_matches(
    train_matches: list[ContextPreparedMatch],
    locked_b2_cfg: B2Config,
    w4_cfg: dict[str, object],
    w2_cfg: dict[str, object],
    *,
    score_cache: dict[tuple[object, ...], float | None] | None = None,
    split_label: str = "unspecified",
    on_tune_call=None,
) -> dict[str, B5Config]:
    """Tune B5_team, B5_ball, and B5_combined strictly on `train_matches` minimizing match-mean Energy Score."""
    if on_tune_call is not None:
        on_tune_call(split_label, [m.match_id for m in train_matches], [m.dataset for m in train_matches])

    cache = score_cache if score_cache is not None else {}
    horizons = tuple(w2_cfg["horizons_s"])
    htol = float(w2_cfg["horizon_tolerance_s"])
    max_age = float(w2_cfg["max_offscreen_age_s"])
    tune_stride = 6

    def _score(cm: ContextPreparedMatch, cfg_cand: B5Config) -> float | None:
        key = (cm.dataset, cm.match_id, cm.policy_id, cm.seed, cm.ball_drop_cfg, max_age, tune_stride, cfg_cand)
        if key not in cache:
            r = _evaluate_b5_on_match(
                cm, cfg_cand, horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age,
                eval_stride=tune_stride, compute_hdr_and_kde=False,
            )
            cache[key] = r[VIS_CAMERA_EXCLUDED]["energy_score_m"]
        return cache[key]

    # 1. Tune B5_team_shape_context
    best_team_es = float("inf")
    best_team_cfg = B5Config(b2=locked_b2_cfg, use_team_context=True, use_ball_context=False, method_id=B5_TEAM_METHOD_ID)
    tgrid = w4_cfg["b5_team_tuning_grid"]
    for lam in tgrid["lambda_team"]:
        for pf in tgrid["pair_var_floor_m2"]:
            cand = B5Config(
                b2=locked_b2_cfg,
                use_team_context=True,
                lambda_team=float(lam),
                pair_var_floor_m2=float(pf),
                use_ball_context=False,
                method_id=B5_TEAM_METHOD_ID,
            )
            sc = [_score(m, cand) for m in train_matches]
            m_es = float(np.mean([s for s in sc if s is not None]))
            if m_es < best_team_es:
                best_team_es = m_es
                best_team_cfg = cand

    # 2. Tune B5_ball_delta_ablation
    best_ball_es = float("inf")
    best_ball_cfg = B5Config(b2=locked_b2_cfg, use_team_context=False, use_ball_context=True, method_id=B5_BALL_METHOD_ID)
    bgrid = w4_cfg["b5_ball_tuning_grid"]
    for lb in bgrid["lambda_ball"]:
        for gx in bgrid["ball_gain_x"]:
            cand = B5Config(
                b2=locked_b2_cfg,
                use_team_context=False,
                use_ball_context=True,
                lambda_ball=float(lb),
                ball_gain_x=float(gx),
                ball_gain_y=round(float(gx) * 0.5, 4),
                method_id=B5_BALL_METHOD_ID,
            )
            sc = [_score(m, cand) for m in train_matches]
            m_es = float(np.mean([s for s in sc if s is not None]))
            if m_es < best_ball_es:
                best_ball_es = m_es
                best_ball_cfg = cand

    # 3. Tune B5_team_ball_combined (anchored on best_team_cfg + best ball gains, tuning combined ball lambda)
    best_comb_es = float("inf")
    best_comb_cfg = replace(
        best_team_cfg,
        use_ball_context=True,
        lambda_ball=best_ball_cfg.lambda_ball,
        ball_gain_x=best_ball_cfg.ball_gain_x,
        ball_gain_y=best_ball_cfg.ball_gain_y,
        method_id=B5_COMBINED_METHOD_ID,
    )
    for lb_c in w4_cfg["b5_combined_ball_lambda_grid"]:
        cand = replace(
            best_team_cfg,
            use_ball_context=True,
            lambda_ball=float(lb_c),
            ball_gain_x=best_ball_cfg.ball_gain_x,
            ball_gain_y=best_ball_cfg.ball_gain_y,
            method_id=B5_COMBINED_METHOD_ID,
        )
        sc = [_score(m, cand) for m in train_matches]
        m_es = float(np.mean([s for s in sc if s is not None]))
        if m_es < best_comb_es:
            best_comb_es = m_es
            best_comb_cfg = cand

    return {
        B5_TEAM_METHOD_ID: best_team_cfg,
        B5_BALL_METHOD_ID: best_ball_cfg,
        B5_COMBINED_METHOD_ID: best_comb_cfg,
    }


def _consensus_b5_cfg(cfgs: list[B5Config]) -> B5Config:
    """Modal consensus parameter selection across DFL LOMO folds (never touches Metrica)."""
    counts = Counter(cfgs)
    return counts.most_common(1)[0][0]


def _compute_contextual_strata_for_match(
    cm: ContextPreparedMatch,
    b2_recs: list,
    b5_recs: list,
    gt_lookup: dict[tuple[int, int, str], np.ndarray],
    ctx_meta: dict[tuple[int, int, str], dict[str, object]],
    *,
    max_age_s: float = 10.0,
    near_ball_thresh_m: float = 25.0,
) -> dict[str, dict[str, object]]:
    """Post-hoc contextual stratification (retrospective ball-GT distance NEVER enters inference)."""
    # Build frame->ball_gt lookup strictly for retrospective near/far-from-ball diagnostic stratum
    ball_gt_by_pf: dict[tuple[int, int], np.ndarray] = {}
    for pdata in cm.periods:
        bxy = cm.ball_gt_xy_by_period[pdata.period]
        bav = cm.ball_gt_avail_by_period[pdata.period]
        for t in range(len(pdata.frame_ids)):
            if bav[t] and np.all(np.isfinite(bxy[t])):
                ball_gt_by_pf[(pdata.period, int(pdata.frame_ids[t]))] = bxy[t]

    b2_map = {
        (r.period, r.frame_id, r.entity_id): r
        for r in b2_recs
        if (not r.abstained) and r.visibility_category == VIS_CAMERA_EXCLUDED and r.evidence_age_s is not None and r.evidence_age_s <= max_age_s
    }

    buckets: dict[str, dict[str, list]] = {}

    def _add(stratum: str, y: np.ndarray, r2, r5) -> None:
        b = buckets.setdefault(stratum, {"y": [], "mu2": [], "cov2": [], "mu5": [], "cov5": []})
        b["y"].append(y)
        b["mu2"].append(r2.mean_xy)
        b["cov2"].append(r2.cov_xy)
        b["mu5"].append(r5.mean_xy)
        b["cov5"].append(r5.cov_xy)

    for r5 in b5_recs:
        if r5.abstained or r5.visibility_category != VIS_CAMERA_EXCLUDED:
            continue
        if r5.evidence_age_s is None or r5.evidence_age_s > max_age_s:
            continue
        key = (r5.period, r5.frame_id, r5.entity_id)
        r2 = b2_map.get(key)
        if r2 is None:
            continue
        y = gt_lookup[key]
        m = ctx_meta.get(key, {})

        # 1. Ball observable vs unavailable
        _add("ball_observable" if m.get("ball_obs_now") else "ball_unavailable", y, r2, r5)

        # 2. Teammate visibility strength (co-observed same-team teammates)
        nco = int(m.get("n_coobs_teammates", 0))
        if nco <= 2:
            _add("teammates_weak_0_to_2", y, r2, r5)
        elif nco <= 4:
            _add("teammates_moderate_3_to_4", y, r2, r5)
        else:
            _add("teammates_strong_5_plus", y, r2, r5)

        # 3. Evidence-age strata
        age = float(r5.evidence_age_s)
        if age <= 2.0:
            _add("age_short_0_to_2s", y, r2, r5)
        elif age <= 5.0:
            _add("age_mid_2_to_5s", y, r2, r5)
        else:
            _add("age_long_5_to_10s", y, r2, r5)

        # 4. Retrospective diagnostic only: near-ball vs far-from-ball using true ball GT
        bgt = ball_gt_by_pf.get((r5.period, r5.frame_id))
        if bgt is not None:
            dist_b = float(np.linalg.norm(y - bgt))
            _add("retrospective_near_ball_le_25m" if dist_b <= near_ball_thresh_m else "retrospective_far_ball_gt_25m", y, r2, r5)

    out: dict[str, dict[str, object]] = {}
    rng_s = np.random.default_rng(202604)
    for st, data in sorted(buckets.items()):
        ys = np.asarray(data["y"], dtype=np.float64)
        mu2 = np.asarray(data["mu2"], dtype=np.float64)
        cov2 = np.asarray(data["cov2"], dtype=np.float64)
        mu5 = np.asarray(data["mu5"], dtype=np.float64)
        cov5 = np.asarray(data["cov5"], dtype=np.float64)
        mde2 = float(np.mean(np.linalg.norm(mu2 - ys, axis=1)))
        mde5 = float(np.mean(np.linalg.norm(mu5 - ys, axis=1)))
        es2, nll2, _, hc2, ha2 = _batch_gaussian_metrics(ys, mu2, cov2, rng_s, n_samples=32, compute_hdr=True)
        es5, nll5, _, hc5, ha5 = _batch_gaussian_metrics(ys, mu5, cov5, rng_s, n_samples=32, compute_hdr=True)
        out[st] = {
            "count": int(len(ys)),
            "B2_mde_m": round(mde2, 4),
            "B5_mde_m": round(mde5, 4),
            "delta_mde_m": round(mde5 - mde2, 4),
            "B2_es_m": round(float(np.mean(es2)), 4),
            "B5_es_m": round(float(np.mean(es5)), 4),
            "delta_es_m": round(float(np.mean(es5) - np.mean(es2)), 4),
            "B2_nll_nats": round(float(np.mean(nll2)), 4),
            "B5_nll_nats": round(float(np.mean(nll5)), 4),
            "B2_hdr90_cov": round(float(np.mean(hc2["90"])), 4),
            "B5_hdr90_cov": round(float(np.mean(hc5["90"])), 4),
            "B2_hdr90_area_m2": round(float(np.mean(ha2["90"])), 1),
            "B5_hdr90_area_m2": round(float(np.mean(ha5["90"])), 1),
        }
    return out


def _aggregate_strata(per_match_strata: list[dict[str, dict[str, object]]]) -> dict[str, dict[str, object]]:
    """Match-macro aggregation of contextual strata across matches."""
    all_keys = sorted({k for d in per_match_strata for k in d.keys()})
    out = {}
    for k in all_keys:
        entries = [d[k] for d in per_match_strata if k in d and d[k]["count"] > 0]
        if not entries:
            continue
        out[k] = {
            "match_count": len(entries),
            "total_count": int(sum(int(e["count"]) for e in entries)),
            "B2_mde_mean": round(float(np.mean([e["B2_mde_m"] for e in entries])), 4),
            "B5_mde_mean": round(float(np.mean([e["B5_mde_m"] for e in entries])), 4),
            "delta_mde_mean": round(float(np.mean([e["delta_mde_m"] for e in entries])), 4),
            "B2_es_mean": round(float(np.mean([e["B2_es_m"] for e in entries])), 4),
            "B5_es_mean": round(float(np.mean([e["B5_es_m"] for e in entries])), 4),
            "delta_es_mean": round(float(np.mean([e["delta_es_m"] for e in entries])), 4),
            "B2_hdr90_cov_mean": round(float(np.mean([e["B2_hdr90_cov"] for e in entries])), 4),
            "B5_hdr90_cov_mean": round(float(np.mean([e["B5_hdr90_cov"] for e in entries])), 4),
            "B2_hdr90_area_mean": round(float(np.mean([e["B2_hdr90_area_m2"] for e in entries])), 1),
            "B5_hdr90_area_mean": round(float(np.mean([e["B5_hdr90_area_m2"] for e in entries])), 1),
        }
    return out


def _extract_failure_cases(
    match_id: str,
    b2_recs: list,
    b5_recs: list,
    gt_lookup: dict[tuple[int, int, str], np.ndarray],
    ctx_meta: dict[tuple[int, int, str], dict[str, object]],
    *,
    max_age_s: float = 10.0,
) -> dict[str, object]:
    """Identify honest failure cases: worst B5 episode errors and worst B5 regressions vs B2."""
    b2_map = {
        (r.period, r.frame_id, r.entity_id): r
        for r in b2_recs
        if (not r.abstained) and r.visibility_category == VIS_CAMERA_EXCLUDED and r.evidence_age_s is not None and r.evidence_age_s <= max_age_s
    }
    by_pe: dict[tuple[int, str], list] = {}
    for r5 in b5_recs:
        if r5.abstained or r5.visibility_category != VIS_CAMERA_EXCLUDED:
            continue
        if r5.evidence_age_s is None or r5.evidence_age_s > max_age_s:
            continue
        key = (r5.period, r5.frame_id, r5.entity_id)
        if key not in b2_map:
            continue
        by_pe.setdefault((r5.period, r5.entity_id), []).append((r5, b2_map[key], gt_lookup[key], ctx_meta.get(key, {})))

    episodes = []
    for (per, eid), items in by_pe.items():
        items.sort(key=lambda x: x[0].timestamp_s)
        cur = []
        for idx, it in enumerate(items):
            cur.append(it)
            is_end = (idx == len(items) - 1) or ((items[idx + 1][0].timestamp_s - it[0].timestamp_s) > 0.5)
            if is_end:
                if len(cur) >= 3:
                    e5 = [float(np.linalg.norm(x[0].mean_xy - x[2])) for x in cur]
                    e2 = [float(np.linalg.norm(x[1].mean_xy - x[2])) for x in cur]
                    gt_disp = float(np.linalg.norm(cur[-1][2] - cur[0][2]))
                    nco_mean = float(np.mean([int(x[3].get("n_coobs_teammates", 0)) for x in cur]))
                    episodes.append({
                        "match_id": match_id,
                        "period": per,
                        "entity_id": eid,
                        "start_ts_s": round(float(cur[0][0].timestamp_s), 2),
                        "end_ts_s": round(float(cur[-1][0].timestamp_s), 2),
                        "max_age_s": round(float(cur[-1][0].evidence_age_s), 2),
                        "gt_disp_m": round(gt_disp, 2),
                        "mean_coobs_teammates": round(nco_mean, 1),
                        "B2_mde_m": round(float(np.mean(e2)), 2),
                        "B5_mde_m": round(float(np.mean(e5)), 2),
                        "B2_end_err_m": round(e2[-1], 2),
                        "B5_end_err_m": round(e5[-1], 2),
                        "delta_mde_m": round(float(np.mean(e5) - np.mean(e2)), 2),
                    })
                cur = []

    worst_b5 = sorted(episodes, key=lambda e: e["B5_mde_m"], reverse=True)[:5]
    worst_regressions = sorted(episodes, key=lambda e: e["delta_mde_m"], reverse=True)[:5]
    best_gains = sorted(episodes, key=lambda e: e["delta_mde_m"])[:5]
    # Also locate Week 2's documented J01APO transition sprint episode if present
    j01apo = [e for e in episodes if "J01APO" in e["entity_id"] and e["gt_disp_m"] > 20.0]
    return {
        "n_episodes_ge_3_steps": len(episodes),
        "worst_b5_mde_episodes": worst_b5,
        "worst_b5_regressions_vs_b2": worst_regressions,
        "largest_b5_improvements_vs_b2": best_gains,
        "week2_j01apo_sprint_episodes": sorted(j01apo, key=lambda e: e["gt_disp_m"], reverse=True)[:3],
    }


def run_week4_split_protocol(
    dfl_prepared: dict[str, ContextPreparedMatch],
    metrica_prepared: dict[str, ContextPreparedMatch],
    locked_w2_b2_by_match: dict[str, B2Config],
    locked_w2_consensus_b2: B2Config,
    locked_w2_dfl_metrics: dict[str, dict[str, dict[str, object]]],
    locked_w2_metrica_metrics: dict[str, dict[str, dict[str, object]]],
    w4_cfg: dict[str, object],
    w2_cfg: dict[str, object],
    *,
    eval_stride: int = 2,
    on_tune_call=None,
) -> dict[str, object]:
    """Run Week 4 split protocol (7 DFL LOMO + Fortuna grouped + 3 Metrica zero-shot + negative controls)."""
    fortuna_ids = list(w2_cfg["fortuna_dusseldorf_matches"])
    non_fortuna_ids = list(w2_cfg["non_fortuna_dfl_matches"])
    dfl_ids = sorted(fortuna_ids + non_fortuna_ids)
    metrica_ids = list(w2_cfg["metrica_zero_shot_matches"])
    horizons = tuple(w2_cfg["horizons_s"])
    htol = float(w2_cfg["horizon_tolerance_s"])
    max_age = float(w2_cfg["max_offscreen_age_s"])
    nc_seed = int(w4_cfg["negative_control_seed"])
    near_thresh = float(w4_cfg["near_ball_diagnostic_threshold_m"])

    score_cache: dict[tuple[object, ...], float | None] = {}
    b5_methods = (B5_TEAM_METHOD_ID, B5_BALL_METHOD_ID, B5_COMBINED_METHOD_ID, NC_SHUFFLED_TEAM_ID, NC_SHUFFLED_BALL_ID)

    # ---- 1. Primary: DFL 7-Match LOMO ----
    dfl_reports: dict[str, list[dict[str, object]]] = {m: [] for m in b5_methods}
    dfl_folds_out = []
    tuned_team_cfgs: list[B5Config] = []
    tuned_ball_cfgs: list[B5Config] = []
    tuned_comb_cfgs: list[B5Config] = []
    dfl_strata_list = []
    j03wmx_failures: dict[str, object] = {}

    for test_mid in dfl_ids:
        train_ms = [dfl_prepared[m] for m in dfl_ids if m != test_mid]
        test_m = dfl_prepared[test_mid]
        b2_c = locked_w2_b2_by_match[test_mid]
        tuned = _tune_b5_on_train_matches(
            train_ms, b2_c, w4_cfg, w2_cfg,
            score_cache=score_cache,
            split_label=f"w4_dfl_lomo_test={test_mid}",
            on_tune_call=on_tune_call,
        )
        tuned_team_cfgs.append(tuned[B5_TEAM_METHOD_ID])
        tuned_ball_cfgs.append(tuned[B5_BALL_METHOD_ID])
        tuned_comb_cfgs.append(tuned[B5_COMBINED_METHOD_ID])

        r_team, recs_team, gt_l, ctx_meta = _evaluate_b5_on_match(
            test_m, tuned[B5_TEAM_METHOD_ID], horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age,
            eval_stride=eval_stride, return_records_and_meta=True,
        )
        # Obtain exact B2 predictions on same match for paired strata & failure-case comparison (use_team=False, use_ball=False)
        b2_equiv_cfg = B5Config(b2=b2_c, use_team_context=False, use_ball_context=False, method_id="B2_windowed_damped_cv")
        _, recs_b2, _, _ = _evaluate_b5_on_match(
            test_m, b2_equiv_cfg, horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age,
            eval_stride=eval_stride, compute_hdr_and_kde=False, return_records_and_meta=True,
        )
        dfl_strata_list.append(
            _compute_contextual_strata_for_match(
                test_m, recs_b2, recs_team, gt_l, ctx_meta, max_age_s=max_age, near_ball_thresh_m=near_thresh
            )
        )
        if test_mid == "DFL-MAT-J03WMX":
            j03wmx_failures = _extract_failure_cases(test_mid, recs_b2, recs_team, gt_l, ctx_meta, max_age_s=max_age)

        r_ball = _evaluate_b5_on_match(
            test_m, tuned[B5_BALL_METHOD_ID], horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age, eval_stride=eval_stride
        )
        r_comb = _evaluate_b5_on_match(
            test_m, tuned[B5_COMBINED_METHOD_ID], horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age, eval_stride=eval_stride
        )
        r_nc_t = _evaluate_b5_on_match(
            test_m, replace(tuned[B5_TEAM_METHOD_ID], method_id=NC_SHUFFLED_TEAM_ID),
            horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age, eval_stride=eval_stride, shuffle_team_seed=nc_seed,
        )
        r_nc_b = _evaluate_b5_on_match(
            test_m, replace(tuned[B5_BALL_METHOD_ID], method_id=NC_SHUFFLED_BALL_ID),
            horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age, eval_stride=eval_stride, shuffle_ball_seed=nc_seed,
        )

        fold_m = {
            B5_TEAM_METHOD_ID: r_team,
            B5_BALL_METHOD_ID: r_ball,
            B5_COMBINED_METHOD_ID: r_comb,
            NC_SHUFFLED_TEAM_ID: r_nc_t,
            NC_SHUFFLED_BALL_ID: r_nc_b,
        }
        for mk in b5_methods:
            dfl_reports[mk].append(fold_m[mk])
        dfl_folds_out.append({
            "test_match": test_mid,
            "tuned_params": {
                B5_TEAM_METHOD_ID: {
                    "lambda_team": tuned[B5_TEAM_METHOD_ID].lambda_team,
                    "pair_var_floor_m2": tuned[B5_TEAM_METHOD_ID].pair_var_floor_m2,
                },
                B5_BALL_METHOD_ID: {
                    "lambda_ball": tuned[B5_BALL_METHOD_ID].lambda_ball,
                    "ball_gain_x": tuned[B5_BALL_METHOD_ID].ball_gain_x,
                    "ball_gain_y": tuned[B5_BALL_METHOD_ID].ball_gain_y,
                },
                B5_COMBINED_METHOD_ID: {
                    "lambda_team": tuned[B5_COMBINED_METHOD_ID].lambda_team,
                    "pair_var_floor_m2": tuned[B5_COMBINED_METHOD_ID].pair_var_floor_m2,
                    "lambda_ball": tuned[B5_COMBINED_METHOD_ID].lambda_ball,
                },
            },
            "metrics": fold_m,
        })
        b2_mde = locked_w2_dfl_metrics[test_mid]["B2_windowed_damped_cv"][VIS_CAMERA_EXCLUDED]["mde_m"]
        b2_es = locked_w2_dfl_metrics[test_mid]["B2_windowed_damped_cv"][VIS_CAMERA_EXCLUDED]["energy_score_m"]
        print(
            f"  [W4 LOMO {test_mid}] B2={b2_mde}/{b2_es} | "
            f"B5_team={r_team[VIS_CAMERA_EXCLUDED]['mde_m']}/{r_team[VIS_CAMERA_EXCLUDED]['energy_score_m']} | "
            f"B5_ball={r_ball[VIS_CAMERA_EXCLUDED]['mde_m']}/{r_ball[VIS_CAMERA_EXCLUDED]['energy_score_m']} | "
            f"B5_comb={r_comb[VIS_CAMERA_EXCLUDED]['mde_m']}/{r_comb[VIS_CAMERA_EXCLUDED]['energy_score_m']} | "
            f"NC_shuf_tm={r_nc_t[VIS_CAMERA_EXCLUDED]['mde_m']}/{r_nc_t[VIS_CAMERA_EXCLUDED]['energy_score_m']}",
            flush=True,
        )

    dfl_summary = {
        mk: {
            VIS_CAMERA_EXCLUDED: aggregate_match_metrics(dfl_reports[mk], VIS_CAMERA_EXCLUDED),
            VIS_IN_FOV_DETECTOR_MISS: aggregate_match_metrics(dfl_reports[mk], VIS_IN_FOV_DETECTOR_MISS),
        }
        for mk in b5_methods
    }

    # ---- 2. Secondary: Fortuna Düsseldorf Grouped Sensitivity ----
    fortuna_ms = [dfl_prepared[m] for m in fortuna_ids]
    non_fortuna_ms = [dfl_prepared[m] for m in non_fortuna_ids]
    t_nf = _tune_b5_on_train_matches(
        non_fortuna_ms, locked_w2_consensus_b2, w4_cfg, w2_cfg,
        score_cache=score_cache, split_label="w4_fortuna_train_non_fortuna_test_fortuna", on_tune_call=on_tune_call,
    )
    t_f = _tune_b5_on_train_matches(
        fortuna_ms, locked_w2_consensus_b2, w4_cfg, w2_cfg,
        score_cache=score_cache, split_label="w4_fortuna_train_fortuna_test_non_fortuna", on_tune_call=on_tune_call,
    )
    fortuna_out = {
        "note": "Small-sample grouped sensitivity check (5 Fortuna vs 2 non-Fortuna matches); not population-level statistical evidence.",
        "train_non_fortuna_test_fortuna_5": {
            mk: aggregate_match_metrics(
                [_evaluate_b5_on_match(m, t_nf[mk], horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age, eval_stride=eval_stride) for m in fortuna_ms],
                VIS_CAMERA_EXCLUDED,
            )
            for mk in (B5_TEAM_METHOD_ID, B5_BALL_METHOD_ID, B5_COMBINED_METHOD_ID)
        },
        "train_fortuna_test_non_fortuna_2": {
            mk: aggregate_match_metrics(
                [_evaluate_b5_on_match(m, t_f[mk], horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age, eval_stride=eval_stride) for m in non_fortuna_ms],
                VIS_CAMERA_EXCLUDED,
            )
            for mk in (B5_TEAM_METHOD_ID, B5_BALL_METHOD_ID, B5_COMBINED_METHOD_ID)
        },
    }

    # ---- 3. External: Metrica 3-Match Zero-Shot (ZERO Metrica tuning!) ----
    cons_team = _consensus_b5_cfg(tuned_team_cfgs)
    cons_ball = _consensus_b5_cfg(tuned_ball_cfgs)
    cons_comb = _consensus_b5_cfg(tuned_comb_cfgs)
    met_reports: dict[str, list[dict[str, object]]] = {m: [] for m in b5_methods}
    met_per_match_out = []
    met_strata_list = []

    for mid in metrica_ids:
        cm = metrica_prepared[mid]
        r_team, recs_team, gt_l, ctx_meta = _evaluate_b5_on_match(
            cm, cons_team, horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age,
            eval_stride=eval_stride, return_records_and_meta=True,
        )
        b2_equiv_cfg = B5Config(b2=locked_w2_consensus_b2, use_team_context=False, use_ball_context=False, method_id="B2_windowed_damped_cv")
        _, recs_b2, _, _ = _evaluate_b5_on_match(
            cm, b2_equiv_cfg, horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age,
            eval_stride=eval_stride, compute_hdr_and_kde=False, return_records_and_meta=True,
        )
        met_strata_list.append(
            _compute_contextual_strata_for_match(
                cm, recs_b2, recs_team, gt_l, ctx_meta, max_age_s=max_age, near_ball_thresh_m=near_thresh
            )
        )
        r_ball = _evaluate_b5_on_match(cm, cons_ball, horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age, eval_stride=eval_stride)
        r_comb = _evaluate_b5_on_match(cm, cons_comb, horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age, eval_stride=eval_stride)
        r_nc_t = _evaluate_b5_on_match(
            cm, replace(cons_team, method_id=NC_SHUFFLED_TEAM_ID),
            horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age, eval_stride=eval_stride, shuffle_team_seed=nc_seed,
        )
        r_nc_b = _evaluate_b5_on_match(
            cm, replace(cons_ball, method_id=NC_SHUFFLED_BALL_ID),
            horizons_s=horizons, horizon_tol_s=htol, max_age_s=max_age, eval_stride=eval_stride, shuffle_ball_seed=nc_seed,
        )
        mm = {
            B5_TEAM_METHOD_ID: r_team,
            B5_BALL_METHOD_ID: r_ball,
            B5_COMBINED_METHOD_ID: r_comb,
            NC_SHUFFLED_TEAM_ID: r_nc_t,
            NC_SHUFFLED_BALL_ID: r_nc_b,
        }
        for mk in b5_methods:
            met_reports[mk].append(mm[mk])
        met_per_match_out.append({"match_id": mid, "metrics": mm})
        b2_mde = locked_w2_metrica_metrics[mid]["B2_windowed_damped_cv"][VIS_CAMERA_EXCLUDED]["mde_m"]
        b2_es = locked_w2_metrica_metrics[mid]["B2_windowed_damped_cv"][VIS_CAMERA_EXCLUDED]["energy_score_m"]
        print(
            f"  [W4 Metrica {mid}] B2={b2_mde}/{b2_es} | "
            f"B5_team={r_team[VIS_CAMERA_EXCLUDED]['mde_m']}/{r_team[VIS_CAMERA_EXCLUDED]['energy_score_m']} | "
            f"B5_ball={r_ball[VIS_CAMERA_EXCLUDED]['mde_m']}/{r_ball[VIS_CAMERA_EXCLUDED]['energy_score_m']} | "
            f"B5_comb={r_comb[VIS_CAMERA_EXCLUDED]['mde_m']}/{r_comb[VIS_CAMERA_EXCLUDED]['energy_score_m']} | "
            f"NC_shuf_tm={r_nc_t[VIS_CAMERA_EXCLUDED]['mde_m']}/{r_nc_t[VIS_CAMERA_EXCLUDED]['energy_score_m']}",
            flush=True,
        )

    met_summary = {
        mk: {
            VIS_CAMERA_EXCLUDED: aggregate_match_metrics(met_reports[mk], VIS_CAMERA_EXCLUDED),
            VIS_IN_FOV_DETECTOR_MISS: aggregate_match_metrics(met_reports[mk], VIS_IN_FOV_DETECTOR_MISS),
        }
        for mk in b5_methods
    }

    # ---- 4. Paired Match-Level Comparisons against locked B2, B3, B4_oracle & Negative Controls ----
    dfl_b2_list = [locked_w2_dfl_metrics[m]["B2_windowed_damped_cv"] for m in dfl_ids]
    dfl_b3_list = [locked_w2_dfl_metrics[m]["B3_ou_kalman"] for m in dfl_ids]
    dfl_b4_list = [locked_w2_dfl_metrics[m][B4_METHOD_ID] for m in dfl_ids]

    met_b2_list = [locked_w2_metrica_metrics[m]["B2_windowed_damped_cv"] for m in metrica_ids]
    met_b3_list = [locked_w2_metrica_metrics[m]["B3_ou_kalman"] for m in metrica_ids]
    met_b4_list = [locked_w2_metrica_metrics[m][B4_METHOD_ID] for m in metrica_ids]

    def _paired_pack(mids, b2l, b3l, b4l, reps):
        return {
            "B5_team_vs_B2": compute_paired_match_comparisons(mids, reps[B5_TEAM_METHOD_ID], b2l, method_a=B5_TEAM_METHOD_ID, method_b="B2_windowed_damped_cv"),
            "B5_team_vs_B3": compute_paired_match_comparisons(mids, reps[B5_TEAM_METHOD_ID], b3l, method_a=B5_TEAM_METHOD_ID, method_b="B3_ou_kalman"),
            "B5_team_vs_B4_oracle": compute_paired_match_comparisons(mids, reps[B5_TEAM_METHOD_ID], b4l, method_a=B5_TEAM_METHOD_ID, method_b=B4_METHOD_ID),
            "B5_ball_vs_B2": compute_paired_match_comparisons(mids, reps[B5_BALL_METHOD_ID], b2l, method_a=B5_BALL_METHOD_ID, method_b="B2_windowed_damped_cv"),
            "B5_combined_vs_B5_team": compute_paired_match_comparisons(mids, reps[B5_COMBINED_METHOD_ID], reps[B5_TEAM_METHOD_ID], method_a=B5_COMBINED_METHOD_ID, method_b=B5_TEAM_METHOD_ID),
            "B5_team_vs_NC_shuffled_team": compute_paired_match_comparisons(mids, reps[B5_TEAM_METHOD_ID], reps[NC_SHUFFLED_TEAM_ID], method_a=B5_TEAM_METHOD_ID, method_b=NC_SHUFFLED_TEAM_ID),
            "B5_ball_vs_NC_shuffled_ball": compute_paired_match_comparisons(mids, reps[B5_BALL_METHOD_ID], reps[NC_SHUFFLED_BALL_ID], method_a=B5_BALL_METHOD_ID, method_b=NC_SHUFFLED_BALL_ID),
        }

    return {
        "dfl_lomo_summary": dfl_summary,
        "dfl_lomo_folds": dfl_folds_out,
        "dfl_lomo_paired_comparisons": _paired_pack(dfl_ids, dfl_b2_list, dfl_b3_list, dfl_b4_list, dfl_reports),
        "dfl_contextual_strata_b5_team_vs_b2": _aggregate_strata(dfl_strata_list),
        "fortuna_grouped_sensitivity": fortuna_out,
        "metrica_zero_shot_consensus_params": {
            B5_TEAM_METHOD_ID: {"lambda_team": cons_team.lambda_team, "pair_var_floor_m2": cons_team.pair_var_floor_m2},
            B5_BALL_METHOD_ID: {"lambda_ball": cons_ball.lambda_ball, "ball_gain_x": cons_ball.ball_gain_x, "ball_gain_y": cons_ball.ball_gain_y},
            B5_COMBINED_METHOD_ID: {
                "lambda_team": cons_comb.lambda_team,
                "pair_var_floor_m2": cons_comb.pair_var_floor_m2,
                "lambda_ball": cons_comb.lambda_ball,
                "ball_gain_x": cons_comb.ball_gain_x,
                "ball_gain_y": cons_comb.ball_gain_y,
            },
        },
        "metrica_zero_shot_summary": met_summary,
        "metrica_zero_shot_per_match": met_per_match_out,
        "metrica_zero_shot_paired_comparisons": _paired_pack(metrica_ids, met_b2_list, met_b3_list, met_b4_list, met_reports),
        "metrica_contextual_strata_b5_team_vs_b2": _aggregate_strata(met_strata_list),
        "failure_case_analysis_j03wmx": j03wmx_failures,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run Week 4 causal context-aware off-screen estimation benchmark.")
    p.add_argument("--config", default="research/real_data/configs/week4_context.json")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out-dir", default="data/external/normalized/week4_outputs")
    a = p.parse_args()

    t0 = time.perf_counter()
    w4_cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    w2_results = json.loads(Path(w4_cfg["week2_results_path"]).read_text(encoding="utf-8"))
    w2_cfg = w2_results["config"]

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
    metrica_ids = list(w2_cfg["metrica_zero_shot_matches"])

    locked_w2_b2_by_match = {
        f["test_match"]: B2Config(**f["tuned_params"]["B2_windowed_damped_cv"])
        for f in w2_results["dfl_lomo_folds"]
    }
    locked_w2_consensus_b2 = B2Config(**w2_results["metrica_zero_shot_consensus_params"]["B2_windowed_damped_cv"])
    locked_w2_dfl_metrics = {f["test_match"]: f["metrics"] for f in w2_results["dfl_lomo_folds"]}
    locked_w2_metrica_metrics = {f["match_id"]: f["metrics"] for f in w2_results["metrica_zero_shot_per_match"]}

    print("[Week4] Loading all 10 matches with strictly camera-masked player & ball observations...", flush=True)
    dfl_prep: dict[str, ContextPreparedMatch] = {}
    for mid in dfl_ids:
        ps = _load_match_periods(norm_path, "dfl_idsse", mid, inf_fps, cache_dir)
        base = PreparedMatch("dfl_idsse", mid, ps, policy_id, drop_cfg, seed)
        dfl_prep[mid] = ContextPreparedMatch(base, ball_drop_cfg)
        print(f"  [DFL] {mid} ball_obs={dfl_prep[mid].ball_observability_summary}", flush=True)

    met_prep: dict[str, ContextPreparedMatch] = {}
    for mid in metrica_ids:
        ps = _load_match_periods(norm_path, "metrica", mid, inf_fps, cache_dir)
        base = PreparedMatch("metrica", mid, ps, policy_id, drop_cfg, seed)
        met_prep[mid] = ContextPreparedMatch(base, ball_drop_cfg)
        print(f"  [Metrica] {mid} ball_obs={met_prep[mid].ball_observability_summary}", flush=True)

    print("\n[Week4] Running 7-fold DFL LOMO + Fortuna grouped + 3-match Metrica zero-shot + negative controls...", flush=True)
    split_out = run_week4_split_protocol(
        dfl_prep,
        met_prep,
        locked_w2_b2_by_match,
        locked_w2_consensus_b2,
        locked_w2_dfl_metrics,
        locked_w2_metrica_metrics,
        w4_cfg,
        w2_cfg,
        eval_stride=2,
    )

    report = {
        "experiment_id": w4_cfg["experiment_id"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "config": w4_cfg,
        "epistemic_notice": (
            "All B5 methods are strictly causal and non-oracle (uses_oracle_visibility_category=False), consuming only "
            "camera-and-dropout masked player detections, observable team IDs, and camera-and-dropout masked ball detections. "
            "No static provider roles, goalkeeper labels, provider events, or hidden off-screen ground truth are used. "
            "B4 remains an explicitly oracle-conditioned geometric ablation reference."
        ),
        "ball_observability_summaries": {
            "dfl": {m: dfl_prep[m].ball_observability_summary for m in dfl_ids},
            "metrica": {m: met_prep[m].ball_observability_summary for m in metrica_ids},
        },
        **split_out,
    }
    out_file = out_path / "week4_benchmark_results.json"
    write_json(out_file, report)
    print(f"\n[Week4] Done in {report['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
