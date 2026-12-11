"""Week 6 Level A Benchmark Harness: Identity Continuity & Probabilistic Re-Entry Association.

Evaluates R0–R5 across all 7 DFL/IDSSE matches (LOMO, train-only tuning of R4/R5 unknown prior
and abstention threshold) and 3 Metrica Sports matches (strictly zero-shot, zero Metrica tuning),
plus team-corruption, spatial-prior, camera-policy, and downstream full-pitch reconstruction impact.

Outputs strictly to Git-ignored `data/external/normalized/week6_outputs/week6_level_a_results.json`.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.context import B5Config
from baselines.kinematic import B2Config
from baselines.negative_evidence import NegativeEvidenceConfig
from evaluation.week2_benchmark import PreparedMatch, _load_match_periods
from identity.association import (
    AssociationConfig,
    DEFAULT_ASSOCIATION_CONFIGS,
    PeriodAssociationOutput,
    run_online_association_period,
)
from identity.fragmentation import (
    FragmentationGroundTruth,
    FragmentedPeriodStream,
    TEAM_NOISE_PRESETS,
    TeamNoiseConfig,
    build_level_a_fragmented_period,
)
from identity.metrics import (
    aggregate_match_association_metrics,
    evaluate_association_period,
)
from loaders.common_schema import write_json
from visibility.camera_uncertainty import (
    CAMERA_NOISE_PRESETS,
    simulate_estimated_camera_observations,
)
from visibility.policies import DEFAULT_CAMERA_POLICIES
from visibility.visibility_sim import DetectorDropoutConfig


def _fragment_prepared_match(
    pm: PreparedMatch,
    *,
    cam_noise_name: str = "realistic_primary",
    team_noise: TeamNoiseConfig = TEAM_NOISE_PRESETS["noisy_team_5pct"],
    seed_base: int = 6001,
) -> list[tuple[FragmentedPeriodStream, FragmentationGroundTruth]]:
    mid_hash = sum(ord(c) for c in pm.match_id)
    noise_cfg = CAMERA_NOISE_PRESETS[cam_noise_name]
    out: list[tuple[FragmentedPeriodStream, FragmentationGroundTruth]] = []
    for pdata in pm.periods:
        true_cams = pm.camera_states_by_period[pdata.period]
        est_cams = simulate_estimated_camera_observations(
            true_cams, noise_cfg, seed=5001 + mid_hash + pdata.period * 97
        )
        stream, truth = build_level_a_fragmented_period(
            pdata,
            pm.obs_xy_by_period[pdata.period],
            pm.categories_by_period[pdata.period],
            est_cams,
            team_noise=team_noise,
            seed=seed_base + mid_hash + pdata.period * 131,
        )
        out.append((stream, truth))
    return out


def _prepare_fragmented_match(
    dataset: str,
    match_id: str,
    *,
    norm_root: Path,
    cache_dir: Path,
    policy_name: str = "medium_broadcast",
    cam_noise_name: str = "realistic_primary",
    team_noise: TeamNoiseConfig = TEAM_NOISE_PRESETS["noisy_team_5pct"],
    seed_base: int = 6001,
) -> list[tuple[FragmentedPeriodStream, FragmentationGroundTruth]]:
    periods = _load_match_periods(norm_root, dataset, match_id, 5.0, cache_dir=cache_dir)
    pm = PreparedMatch(
        dataset,
        match_id,
        periods,
        policy_id=policy_name,
        dropout_cfg=DetectorDropoutConfig(miss_rate=0.05, mean_burst_steps=3.0, seed=202604),
        seed=202604,
    )
    return _fragment_prepared_match(pm, cam_noise_name=cam_noise_name, team_noise=team_noise, seed_base=seed_base)


def _eval_method_on_match(
    frag_periods: list[tuple[FragmentedPeriodStream, FragmentationGroundTruth]],
    cfg: AssociationConfig,
    *,
    collect_downstream_spatial: bool = True,
    downstream_eval_stride: int = 10,
) -> tuple[dict[str, Any], list[PeriodAssociationOutput]]:
    """Run one method across all periods of a match and combine period-level stats into match metrics."""
    per_period_metrics: list[dict[str, Any]] = []
    outputs: list[PeriodAssociationOutput] = []
    for stream, truth in frag_periods:
        out = run_online_association_period(
            stream,
            cfg,
            collect_downstream_spatial=collect_downstream_spatial,
            downstream_eval_stride=downstream_eval_stride,
        )
        outputs.append(out)
        per_period_metrics.append(evaluate_association_period(out, truth))

    # Merge periods within a match (pooled across P1 & P2 of the SAME match, so match-macro later weights matches equally)
    if len(per_period_metrics) == 1:
        return per_period_metrics[0], outputs

    # Re-evaluate cleanly by summing counts & averaging weighted rates within match
    counts: dict[str, int] = {}
    for pm in per_period_metrics:
        for k, v in pm["counts"].items():
            counts[k] = counts.get(k, 0) + int(v)

    re_n = max(counts["reentries"], 1)
    init_n = max(counts["initial_births"], 1)
    tp = counts["correct_reentry"]
    fp = counts["false_reentry"] + counts["initial_false_attach"]
    prec = tp / max(tp + fp, 1)
    rec = tp / re_n
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Weighted averages for rates/scores by denominator across P1/P2
    def _wavg(sec: str, key: str, weight_fn) -> float | None:
        num, den = 0.0, 0.0
        for pm in per_period_metrics:
            val = pm.get(sec, {}).get(key)
            w = float(weight_fn(pm))
            if val is not None and w > 0:
                num += val * w
                den += w
        return round(num / den, 4) if den > 0 else None

    assoc = {
        "correct_reentry_rate": round(counts["correct_reentry"] / re_n, 4),
        "false_reentry_rate": round(counts["false_reentry"] / re_n, 4),
        "missed_reentry_rate": round(counts["missed_reentry"] / re_n, 4),
        "initial_birth_false_attach_rate": round(counts["initial_false_attach"] / init_n, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "top1_recall": _wavg("association", "top1_recall", lambda p: p["counts"]["reentries"]),
        "top3_recall": _wavg("association", "top3_recall", lambda p: p["counts"]["reentries"]),
        "top5_recall": _wavg("association", "top5_recall", lambda p: p["counts"]["reentries"]),
        "id_switch_rate": round(counts["id_switches"] / max(counts["total_entity_transitions"], 1), 4),
        "id_fragmentation_ratio": round(counts["n_created_identities"] / max(counts["n_true_entities"], 1), 3),
        "mean_ids_per_true_entity": _wavg("association", "mean_ids_per_true_entity", lambda p: p["counts"]["n_true_entities"]),
        "cluster_purity": _wavg("association", "cluster_purity", lambda p: p["counts"]["total_births"]),
    }

    # Merge coverage-vs-accuracy curve across periods
    c_curve = []
    base_curve = per_period_metrics[0]["confidence"]["coverage_vs_accuracy"]
    for idx, pt in enumerate(base_curve):
        tau = pt["tau"]
        tot_re = sum(p["counts"]["reentries"] for p in per_period_metrics)
        tot_acc_n = sum(p["confidence"]["coverage_vs_accuracy"][idx]["n_accepted"] for p in per_period_metrics if len(p["confidence"]["coverage_vs_accuracy"]) > idx)
        tot_acc_ok = sum(
            p["confidence"]["coverage_vs_accuracy"][idx]["n_accepted"] * (p["confidence"]["coverage_vs_accuracy"][idx]["accepted_accuracy"] or 0.0)
            for p in per_period_metrics
            if len(p["confidence"]["coverage_vs_accuracy"]) > idx and p["confidence"]["coverage_vs_accuracy"][idx]["accepted_accuracy"] is not None
        )
        c_curve.append({
            "tau": tau,
            "n_accepted": int(tot_acc_n),
            "coverage": round(tot_acc_n / max(tot_re, 1), 4),
            "accepted_accuracy": round(tot_acc_ok / tot_acc_n, 4) if tot_acc_n > 0 else None,
        })

    n_gt_in_dorm = sum(int(p["confidence"].get("n_gt_predecessor_in_dormant", 0)) for p in per_period_metrics)
    n_gt_edge_pr = sum(int(p["confidence"].get("n_gt_predecessor_edge_pruned", 0)) for p in per_period_metrics)
    n_gt_comp_pr = sum(int(p["confidence"].get("n_gt_predecessor_completely_pruned", 0)) for p in per_period_metrics)
    confidence = {
        "marginal_distribution_scope": "complete_retained_edges",
        "pruning_mass_diagnostic_kind": "independent_row_softmax_diagnostic_not_exact_joint_posterior",
        "n_scored": sum(p["confidence"]["n_scored"] for p in per_period_metrics),
        "n_true_ranked_gt5": sum(int(p["confidence"].get("n_true_ranked_gt5", 0)) for p in per_period_metrics),
        "n_gt_predecessor_in_dormant": n_gt_in_dorm,
        "n_gt_predecessor_edge_pruned": n_gt_edge_pr,
        "n_gt_predecessor_completely_pruned": n_gt_comp_pr,
        "frac_gt_predecessor_completely_pruned": round(n_gt_comp_pr / re_n, 6),
        "max_prob_sum_err": max(float(p["confidence"].get("max_prob_sum_err", 0.0)) for p in per_period_metrics),
        "assoc_nll_nats": _wavg("confidence", "assoc_nll_nats", lambda p: p["confidence"]["n_scored"]),
        "brier_score": _wavg("confidence", "brier_score", lambda p: p["confidence"]["n_scored"]),
        "ece_10bin": _wavg("confidence", "ece_10bin", lambda p: p["confidence"]["n_scored"]),
        "coverage_vs_accuracy": c_curve,
    }

    def _merge_strata(sec_key: str) -> dict[str, dict[str, Any]]:
        keys = sorted({k for p in per_period_metrics for k in p.get(sec_key, {}).keys()})
        res: dict[str, dict[str, Any]] = {}
        for k in keys:
            tot_n = sum(p[sec_key][k]["n"] for p in per_period_metrics if k in p.get(sec_key, {}))
            if tot_n == 0:
                continue
            entry: dict[str, Any] = {"n": tot_n}
            for mk in ("correct_rate", "false_rate", "missed_rate", "precision", "top1_recall", "top3_recall"):
                num, den = 0.0, 0.0
                for p in per_period_metrics:
                    if k in p.get(sec_key, {}) and mk in p[sec_key][k]:
                        w = float(p[sec_key][k]["n"])
                        num += p[sec_key][k][mk] * w
                        den += w
                if den > 0:
                    entry[mk] = round(num / den, 4)
            res[k] = entry
        return res

    ds_out: dict[str, Any] = {}
    if any(p.get("downstream_spatial") for p in per_period_metrics):
        ds_keys = sorted({k for p in per_period_metrics for k in p.get("downstream_spatial", {}).keys()})
        for k in ds_keys:
            if k.startswith("n_"):
                ds_out[k] = sum(int(p["downstream_spatial"].get(k, 0)) for p in per_period_metrics)
            else:
                w_key = "n_offscreen_eval_samples"
                if "clean_id" in k:
                    w_key = "n_clean_id_samples"
                elif "corrupted_id" in k:
                    w_key = "n_corrupted_id_samples"
                elif "reassociated_id" in k:
                    w_key = "n_reassociated_id_samples"
                val = _wavg("downstream_spatial", k, lambda p, wk=w_key: p.get("downstream_spatial", {}).get(wk, 0))
                if val is not None:
                    ds_out[k] = val

    return {
        "method_id": cfg.method_id,
        "counts": counts,
        "association": assoc,
        "confidence": confidence,
        "by_gap_band": _merge_strata("by_gap_band"),
        "by_gap_cause": _merge_strata("by_gap_cause"),
        "by_simultaneous_reentries": _merge_strata("by_simultaneous_reentries"),
        "by_crowd_proximity": _merge_strata("by_crowd_proximity"),
        "by_role": _merge_strata("by_role"),
        "downstream_spatial": ds_out,
    }, outputs


def _eval_persistent_id_spatial_upper_bound(
    frag_periods: list[tuple[FragmentedPeriodStream, FragmentationGroundTruth]],
    *,
    downstream_eval_stride: int = 10,
) -> dict[str, Any]:
    """Oracle persistent-ID reference (re-links every re-entry via GT) strictly to bound downstream spatial MDE!"""
    # Construct a stream where each true entity keeps a single persistent tracklet ID (oracle upper bound ONLY!)
    from identity.fragmentation import AnonymousFrameObservation

    oracle_periods: list[tuple[FragmentedPeriodStream, FragmentationGroundTruth]] = []
    for stream, truth in frag_periods:
        o_frames = []
        for fr in stream.frames:
            o_tids = tuple(truth.tracklet_to_entity[t] for t in fr.tracklet_ids)
            o_frames.append(
                AnonymousFrameObservation(
                    frame_index=fr.frame_index,
                    frame_id=fr.frame_id,
                    timestamp_s=fr.timestamp_s,
                    tracklet_ids=o_tids,
                    positions_xy=fr.positions_xy,
                    noisy_team_ids=fr.noisy_team_ids,
                    appearance_vecs=None,
                    est_camera=fr.est_camera,
                )
            )
        o_stream = FragmentedPeriodStream(
            evidence_level="oracle_persistent_id_upper_bound",
            dataset=stream.dataset,
            match_id=stream.match_id,
            period=stream.period,
            pitch_length_m=stream.pitch_length_m,
            pitch_width_m=stream.pitch_width_m,
            fps=stream.fps,
            known_team_vocab=stream.known_team_vocab,
            team_noise_label=stream.team_noise_label,
            frames=o_frames,
        )
        o_truth = FragmentationGroundTruth(
            dataset=truth.dataset,
            match_id=truth.match_id,
            period=truth.period,
            tracklet_to_entity={e: e for e in (truth.entity_ids or [])},
            tracklet_truths={},
            birth_order_tracklet_ids=[],
            frame_ids=truth.frame_ids,
            timestamps_s=truth.timestamps_s,
            entity_ids=truth.entity_ids,
            entity_types=truth.entity_types,
            team_ids=truth.team_ids,
            positions_xy=truth.positions_xy,
            gt_available=truth.gt_available,
            visibility_categories=truth.visibility_categories,
        )
        oracle_periods.append((o_stream, o_truth))

    # Run R0 on persistent IDs => never splits, pure persistent-ID B2/B5/B5_neg_ev upper bound!
    cfg_ub = replace(DEFAULT_ASSOCIATION_CONFIGS["R0_no_reentry"], method_id="ORACLE_persistent_id_ref")
    # Evaluate downstream spatial cleanly
    b2_errs, b5_errs, ne_errs = [], [], []
    for o_stream, o_truth in oracle_periods:
        out = run_online_association_period(
            o_stream, cfg_ub, collect_downstream_spatial=True, downstream_eval_stride=downstream_eval_stride
        )
        eid_to_col = {e: idx for idx, e in enumerate(o_truth.entity_ids or [])}
        for sr in out.downstream_spatial:
            col = eid_to_col.get(sr.anchor_tracklet_id)
            if col is None:
                continue
            ti = sr.frame_index
            if not bool(o_truth.gt_available[ti, col]):
                continue
            if o_truth.visibility_categories is not None and o_truth.visibility_categories[ti, col] != "camera_excluded_offscreen":
                continue
            gt_xy = o_truth.positions_xy[ti, col]
            b2_errs.append(float(np.linalg.norm(sr.b2_mean_xy - gt_xy)))
            b5_errs.append(float(np.linalg.norm(sr.b5_mean_xy - gt_xy)))
            ne_errs.append(float(np.linalg.norm(sr.negev_mean_xy - gt_xy)))
    return {
        "n_offscreen_eval_samples": len(b2_errs),
        "b2_mde_m": round(float(np.mean(b2_errs)), 4) if b2_errs else None,
        "b5_mde_m": round(float(np.mean(b5_errs)), 4) if b5_errs else None,
        "b5_negev_mde_m": round(float(np.mean(ne_errs)), 4) if ne_errs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 6 Level A Identity Continuity Benchmark")
    parser.add_argument("--pilot", action="store_true", help="Fast single-match pilot on DFL-MAT-J03WMX")
    args = parser.parse_args()

    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[3]
    cfg_path = repo_root / "research/real_data/configs/week6_identity.json"
    exp_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    norm_root = repo_root / "data/external/normalized"
    cache_dir = norm_root / "week2_cache"
    out_dir = norm_root / "week6_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dfl_matches = [exp_cfg["dfl_matches"][0]] if args.pilot else exp_cfg["dfl_matches"]
    metrica_matches = [] if args.pilot else exp_cfg["metrica_matches"]

    primary_team_noise = TEAM_NOISE_PRESETS[exp_cfg["primary_team_noise_preset"]]
    ds_stride = int(exp_cfg["downstream_eval_stride"])

    print(f"[W6-A] Preparing fragmented matches (pilot={args.pilot}, team_noise={primary_team_noise.label})...", flush=True)
    dfl_frags: dict[str, list[tuple[FragmentedPeriodStream, FragmentationGroundTruth]]] = {}
    for mid in dfl_matches:
        dfl_frags[mid] = _prepare_fragmented_match("dfl_idsse", mid, norm_root=norm_root, cache_dir=cache_dir, team_noise=primary_team_noise)
    metrica_frags: dict[str, list[tuple[FragmentedPeriodStream, FragmentationGroundTruth]]] = {}
    for mid in metrica_matches:
        metrica_frags[mid] = _prepare_fragmented_match("metrica", mid, norm_root=norm_root, cache_dir=cache_dir, team_noise=primary_team_noise)

    # 1. Two-stage train-only DFL LOMO tuning for R5/R4 (zero Metrica tuning!):
    #    Stage 1a: select unknown_log_prior minimizing proper assoc_nll_nats on 6 train matches.
    #    Stage 1b: select tau_accept maximizing re-entry F1 on 6 train matches at selected unknown_log_prior.
    print(f"[W6-A] Step 1: Two-stage train-only DFL LOMO tuning of unknown_log_prior & tau_accept ({time.perf_counter()-t0:.1f}s)...", flush=True)
    unk_grid = exp_cfg["dfl_lomo_tuning_grid"]["unknown_log_prior"]
    tau_grid = exp_cfg["dfl_lomo_tuning_grid"]["tau_accept"]
    anchor_tau = float(tau_grid[1]) if len(tau_grid) > 1 else float(tau_grid[0])

    grid_cache: dict[tuple[str, float, float], dict[str, Any]] = {}
    # Stage 1a: evaluate unknown_log_prior grid at anchor_tau
    for ulp in unk_grid:
        c_try = replace(DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"], unknown_log_prior=ulp, tau_accept=anchor_tau)
        for mid in dfl_matches:
            m_res, _ = _eval_method_on_match(dfl_frags[mid], c_try, collect_downstream_spatial=False)
            grid_cache[(mid, ulp, anchor_tau)] = m_res

    selected_ulp_per_fold: dict[str, float] = {}
    for held_mid in dfl_matches:
        train_mids = [m for m in dfl_matches if m != held_mid] if len(dfl_matches) > 1 else [held_mid]
        best_ulp = min(
            unk_grid,
            key=lambda u: float(np.mean([grid_cache[(m, u, anchor_tau)]["confidence"]["assoc_nll_nats"] for m in train_mids])),
        )
        selected_ulp_per_fold[held_mid] = float(best_ulp)

    # Stage 1b: evaluate remaining tau_grid points only for the distinct ulp values selected by folds
    for ulp in sorted(set(selected_ulp_per_fold.values())):
        for tau in tau_grid:
            if (dfl_matches[0], ulp, tau) in grid_cache:
                continue
            c_try = replace(DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"], unknown_log_prior=ulp, tau_accept=tau)
            for mid in dfl_matches:
                m_res, _ = _eval_method_on_match(dfl_frags[mid], c_try, collect_downstream_spatial=False)
                grid_cache[(mid, ulp, tau)] = m_res

    lomo_selected_params: dict[str, dict[str, float]] = {}
    for held_mid in dfl_matches:
        train_mids = [m for m in dfl_matches if m != held_mid] if len(dfl_matches) > 1 else [held_mid]
        best_ulp = selected_ulp_per_fold[held_mid]
        best_tau = max(
            tau_grid,
            key=lambda t_v: float(np.mean([grid_cache[(m, best_ulp, t_v)]["association"]["f1"] for m in train_mids])),
        )
        lomo_selected_params[held_mid] = {"unknown_log_prior": float(best_ulp), "tau_accept": float(best_tau)}

    consensus_ulp = float(np.median([v["unknown_log_prior"] for v in lomo_selected_params.values()]))
    consensus_tau = float(np.median([v["tau_accept"] for v in lomo_selected_params.values()]))
    print(f"[W6-A]   LOMO consensus: unknown_log_prior={consensus_ulp}, tau_accept={consensus_tau}", flush=True)

    # 2. Evaluate all 6 required baselines R0–R5 (+ R5_no_team geometry-only) across DFL LOMO & Metrica Zero-Shot!
    print(f"[W6-A] Step 2: Running R0–R5 + downstream spatial impact ({time.perf_counter()-t0:.1f}s)...", flush=True)
    method_names = [
        "R0_no_reentry",
        "R1_nearest_position",
        "R2_mahalanobis_b5_negev",
        "R3_team_context_aware",
        "R4_probabilistic_unknown",
        "R5_global_bipartite",
        "R5_geometry_only_no_team",
    ]
    dfl_per_match: dict[str, dict[str, Any]] = {mn: {} for mn in method_names}
    metrica_per_match: dict[str, dict[str, Any]] = {mn: {} for mn in method_names}
    dfl_oracle_ub: dict[str, Any] = {}
    metrica_oracle_ub: dict[str, Any] = {}

    for mid in dfl_matches:
        dfl_oracle_ub[mid] = _eval_persistent_id_spatial_upper_bound(dfl_frags[mid], downstream_eval_stride=ds_stride)
        fold_ulp = lomo_selected_params[mid]["unknown_log_prior"]
        fold_tau = lomo_selected_params[mid]["tau_accept"]
        for mn in method_names:
            if mn == "R5_geometry_only_no_team":
                cfg = replace(
                    DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"],
                    method_id=mn, use_team_cue=False, unknown_log_prior=fold_ulp, tau_accept=fold_tau,
                )
            elif mn in ("R4_probabilistic_unknown", "R5_global_bipartite"):
                cfg = replace(DEFAULT_ASSOCIATION_CONFIGS[mn], unknown_log_prior=fold_ulp, tau_accept=fold_tau)
            else:
                cfg = DEFAULT_ASSOCIATION_CONFIGS[mn]
            m_res, _ = _eval_method_on_match(dfl_frags[mid], cfg, collect_downstream_spatial=True, downstream_eval_stride=ds_stride)
            dfl_per_match[mn][mid] = m_res

    for mid in metrica_matches:
        metrica_oracle_ub[mid] = _eval_persistent_id_spatial_upper_bound(metrica_frags[mid], downstream_eval_stride=ds_stride)
        for mn in method_names:
            if mn == "R5_geometry_only_no_team":
                cfg = replace(
                    DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"],
                    method_id=mn, use_team_cue=False, unknown_log_prior=consensus_ulp, tau_accept=consensus_tau,
                )
            elif mn in ("R4_probabilistic_unknown", "R5_global_bipartite"):
                cfg = replace(DEFAULT_ASSOCIATION_CONFIGS[mn], unknown_log_prior=consensus_ulp, tau_accept=consensus_tau)
            else:
                cfg = DEFAULT_ASSOCIATION_CONFIGS[mn]
            m_res, _ = _eval_method_on_match(metrica_frags[mid], cfg, collect_downstream_spatial=True, downstream_eval_stride=ds_stride)
            metrica_per_match[mn][mid] = m_res

    dfl_summary = {mn: aggregate_match_association_metrics(list(dfl_per_match[mn].values())) for mn in method_names}
    metrica_summary = {mn: aggregate_match_association_metrics(list(metrica_per_match[mn].values())) for mn in method_names} if metrica_matches else {}

    def _agg_ub(ub_dict: dict[str, Any]) -> dict[str, Any]:
        if not ub_dict:
            return {}
        out_u: dict[str, Any] = {"match_count": len(ub_dict)}
        for k in ("b2_mde_m", "b5_mde_m", "b5_negev_mde_m"):
            vals = [v[k] for v in ub_dict.values() if v.get(k) is not None]
            if vals:
                out_u[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=0)), 4)}
        return out_u

    # 3. Ablations on DFL-MAT-J03WMX: (A) Team-label corruption, (B) Spatial prior (B2 vs B5 vs B5_neg_ev), (C) 4 Camera policies
    print(f"[W6-A] Step 3: Running Ablations A (team noise), B (spatial prior), C (4 camera policies) ({time.perf_counter()-t0:.1f}s)...", flush=True)
    ab_mid = "DFL-MAT-J03WMX"
    r5_base = replace(DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"], unknown_log_prior=consensus_ulp, tau_accept=consensus_tau)

    ablation_team_noise: dict[str, Any] = {}
    ab_periods = _load_match_periods(norm_root, "dfl_idsse", ab_mid, 5.0, cache_dir=cache_dir)
    ab_pm_med = PreparedMatch(
        "dfl_idsse", ab_mid, ab_periods, policy_id="medium_broadcast",
        dropout_cfg=DetectorDropoutConfig(miss_rate=0.05, mean_burst_steps=3.0, seed=202604),
        seed=202604,
    )
    for tn_name in ("clean_team", "noisy_team_5pct", "noisy_team_15pct", "noisy_team_30pct", "no_team"):
        tn_cfg = TEAM_NOISE_PRESETS[tn_name]
        frags_t = _fragment_prepared_match(ab_pm_med, team_noise=tn_cfg)
        c_t = replace(
            r5_base,
            method_id=f"R5_{tn_name}",
            use_team_cue=(tn_name != "no_team"),
            assumed_team_flip_prob=max(tn_cfg.flip_prob, 0.05) if tn_name != "clean_team" else 0.05,
        )
        m_res, _ = _eval_method_on_match(frags_t, c_t, collect_downstream_spatial=True, downstream_eval_stride=ds_stride)
        ablation_team_noise[tn_name] = m_res

    ablation_spatial_prior: dict[str, Any] = {}
    for sp_name in ("b2", "b5", "b5_negev"):
        c_sp = replace(r5_base, method_id=f"R5_prior_{sp_name}", spatial_prior=sp_name)
        m_res, _ = _eval_method_on_match(dfl_frags[ab_mid], c_sp, collect_downstream_spatial=False)
        ablation_spatial_prior[sp_name] = m_res

    ablation_camera_policies: dict[str, Any] = {}
    for pol_name in ("tight_follow", "medium_broadcast", "high_lag_broadcast", "wide_tactical"):
        frags_p = _prepare_fragmented_match(
            "dfl_idsse", ab_mid, norm_root=norm_root, cache_dir=cache_dir,
            policy_name=pol_name, team_noise=primary_team_noise,
        )
        m_r1, _ = _eval_method_on_match(frags_p, DEFAULT_ASSOCIATION_CONFIGS["R1_nearest_position"], collect_downstream_spatial=False)
        m_r5, _ = _eval_method_on_match(frags_p, r5_base, collect_downstream_spatial=False)
        ablation_camera_policies[pol_name] = {"R1_nearest_position": m_r1, "R5_global_bipartite": m_r5}

    # Paired per-match summary: R5 vs R1, R5 vs R3, R5 vs R4
    def _paired(pm_dict: dict[str, dict[str, Any]], ma: str, mb: str, sec: str, metric: str, higher_better: bool = True) -> dict[str, Any]:
        mids = sorted(pm_dict[ma].keys())
        diffs = []
        a_win, b_win = 0, 0
        per_m = []
        for mid in mids:
            va = pm_dict[ma][mid][sec][metric]
            vb = pm_dict[mb][mid][sec][metric]
            d = va - vb
            diffs.append(d)
            if (d > 1e-9) if higher_better else (d < -1e-9):
                a_win += 1
            elif (d < -1e-9) if higher_better else (d > 1e-9):
                b_win += 1
            per_m.append({"match_id": mid, "a": va, "b": vb, "diff": round(d, 4)})
        return {
            "mean_diff": round(float(np.mean(diffs)), 4),
            "std_diff": round(float(np.std(diffs, ddof=0)), 4),
            "n_a_better": a_win,
            "n_b_better": b_win,
            "per_match": per_m,
        }

    paired_comparisons = {
        "dfl_r5_vs_r1_f1": _paired(dfl_per_match, "R5_global_bipartite", "R1_nearest_position", "association", "f1", True),
        "dfl_r5_vs_r1_false_rate": _paired(dfl_per_match, "R5_global_bipartite", "R1_nearest_position", "association", "false_reentry_rate", False),
        "dfl_r5_vs_r3_false_rate": _paired(dfl_per_match, "R5_global_bipartite", "R3_team_context_aware", "association", "false_reentry_rate", False),
        "dfl_r5_vs_r3_precision": _paired(dfl_per_match, "R5_global_bipartite", "R3_team_context_aware", "association", "precision", True),
        "dfl_r5_vs_r4_f1": _paired(dfl_per_match, "R5_global_bipartite", "R4_probabilistic_unknown", "association", "f1", True),
        "dfl_r5_vs_r4_nll": _paired(dfl_per_match, "R5_global_bipartite", "R4_probabilistic_unknown", "confidence", "assoc_nll_nats", False),
    }
    if metrica_matches:
        paired_comparisons["metrica_r5_vs_r1_f1"] = _paired(metrica_per_match, "R5_global_bipartite", "R1_nearest_position", "association", "f1", True)
        paired_comparisons["metrica_r5_vs_r3_false_rate"] = _paired(metrica_per_match, "R5_global_bipartite", "R3_team_context_aware", "association", "false_reentry_rate", False)

    payload = {
        "experiment_id": exp_cfg["experiment_id"],
        "evidence_level": "level_a_synthetic_fragmentation",
        "pilot_mode": bool(args.pilot),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "primary_config": {
            "camera_policy": exp_cfg["primary_camera_policy"],
            "camera_noise_preset": exp_cfg["primary_camera_noise_preset"],
            "team_noise_preset": exp_cfg["primary_team_noise_preset"],
            "lomo_selected_params": lomo_selected_params,
            "consensus_unknown_log_prior": consensus_ulp,
            "consensus_tau_accept": consensus_tau,
        },
        "dfl_lomo_summary": dfl_summary,
        "metrica_zero_shot_summary": metrica_summary,
        "oracle_persistent_id_spatial_upper_bound": {
            "dfl": _agg_ub(dfl_oracle_ub),
            "metrica": _agg_ub(metrica_oracle_ub),
        },
        "paired_comparisons": paired_comparisons,
        "dfl_per_match": dfl_per_match,
        "metrica_per_match": metrica_per_match,
        "ablations_j03wmx": {
            "team_noise_corruption": ablation_team_noise,
            "spatial_prior_inside_r5": ablation_spatial_prior,
            "camera_policies": ablation_camera_policies,
        },
    }

    out_file = out_dir / ("week6_level_a_pilot.json" if args.pilot else "week6_level_a_results.json")
    write_json(out_file, payload)
    print(f"[W6-A] Completed in {payload['elapsed_s']:.1f}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
