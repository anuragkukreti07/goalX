"""Week 6.1.1 Candidate-Graph & Assignment Consistency Audit.

Measures across ALL 7 DFL matches, ALL 3 Metrica zero-shot matches, and Level B
(58 geometry-only + top-15 real-appearance SoccerNet GSR clips):
1. Frequency of legacy unpruned Hungarian selecting an edge removed by candidate pruning.
2. Frequency of legacy Hungarian selections rejected due to zero marginal vs < tau_accept.
3. Frequency of sub-threshold blocking cases where post-Hungarian thresholding prevented
   another sufficiently confident candidate (>= max(tau_accept, marg_unk)) from being accepted.
4. Evaluation-only frequency & NLL impact of ground-truth predecessor edges removed by pruning.
5. Exact before (`legacy_unpruned_hungarian=True`) vs after (`legacy_unpruned_hungarian=False`)
   association, confidence, and downstream full-pitch reconstruction metrics.
6. Pruning computational & statistical trade-off on `DFL-MAT-J03WMX` (default pruning vs unpruned).

Preserves all locked Week 0-6 historical JSONs untouched; writes strictly to Git-ignored:
  `data/external/normalized/week6_outputs/week6_1_1_consistency_audit.json`
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.week6_benchmark import (
    _eval_method_on_match,
    _prepare_fragmented_match,
)
from identity.association import (
    AssociationConfig,
    DEFAULT_ASSOCIATION_CONFIGS,
    run_online_association_period,
)
from identity.fragmentation import TEAM_NOISE_PRESETS
from identity.metrics import (
    aggregate_match_association_metrics,
    evaluate_association_period,
)
from identity.soccernet_level_b import (
    list_soccernet_gsr_sequences,
    load_soccernet_gsr_fragmented_sequence,
)
from loaders.common_schema import write_json


def _merge_consistency_diags(diags_list: list[dict[str, Any]]) -> dict[str, Any]:
    int_keys = (
        "n_events_total",
        "n_rows_total",
        "n_rows_gt5_viable",
        "n_pruned_edges_total",
        "n_single_exact",
        "n_multi_exact",
        "n_bp_approx",
        "n_legacy_hungarian_selected_dormant",
        "n_legacy_hungarian_selected_pruned_edge",
        "n_legacy_hungarian_rejected_zero_marginal",
        "n_legacy_hungarian_rejected_below_tau",
        "n_legacy_hungarian_rejected_pos_below_tau",
        "n_subthreshold_blocking_events",
        "n_subthreshold_blocking_rows",
        "n_subthreshold_blocking_reassigned_rows",
        "n_legacy_accepted_total",
        "n_consistent_accepted_total",
        "n_consistent_pruned_violations",
        "n_consistent_threshold_violations",
    )
    agg: dict[str, Any] = {k: 0 for k in int_keys}
    agg["independent_row_pruned_mass_sum"] = 0.0
    agg["max_independent_row_pruned_mass_row"] = 0.0
    agg["component_size_hist"] = {}
    agg["max_row_sum_err"] = 0.0
    agg["max_col_cap_violation"] = 0.0

    for d in diags_list:
        if not d:
            continue
        for k in int_keys:
            agg[k] += int(d.get(k, 0))
        agg["independent_row_pruned_mass_sum"] += float(d.get("independent_row_pruned_mass_sum", d.get("pruned_mass_sum", 0.0)))
        agg["max_independent_row_pruned_mass_row"] = max(
            agg["max_independent_row_pruned_mass_row"],
            float(d.get("max_independent_row_pruned_mass_row", d.get("max_pruned_mass_row", 0.0))),
        )
        for ck, cv in d.get("component_size_hist", {}).items():
            agg["component_size_hist"][ck] = agg["component_size_hist"].get(ck, 0) + int(cv)
        agg["max_row_sum_err"] = max(agg["max_row_sum_err"], float(d.get("max_row_sum_err", 0.0)))
        agg["max_col_cap_violation"] = max(agg["max_col_cap_violation"], float(d.get("max_col_cap_violation", 0.0)))

    n_rows = max(agg["n_rows_total"], 1)
    agg["mean_independent_row_pruned_mass_per_row"] = round(agg["independent_row_pruned_mass_sum"] / n_rows, 8)
    agg["max_independent_row_pruned_mass_row"] = round(agg["max_independent_row_pruned_mass_row"], 6)
    agg["max_row_sum_err"] = float(f"{agg['max_row_sum_err']:.3e}")
    agg["max_col_cap_violation"] = float(f"{agg['max_col_cap_violation']:.3e}")
    return agg


def _merge_gt_pruning_stats(per_unit_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    n_re = sum(int(m["counts"]["reentries"]) for m in per_unit_metrics)
    n_in_dorm = sum(int(m["confidence"]["n_gt_predecessor_in_dormant"]) for m in per_unit_metrics)
    n_edge_pr = sum(int(m["confidence"]["n_gt_predecessor_edge_pruned"]) for m in per_unit_metrics)
    n_comp_pr = sum(int(m["confidence"]["n_gt_predecessor_completely_pruned"]) for m in per_unit_metrics)
    return {
        "total_reentries": n_re,
        "n_gt_predecessor_in_dormant": n_in_dorm,
        "n_gt_predecessor_edge_pruned": n_edge_pr,
        "n_gt_predecessor_completely_pruned": n_comp_pr,
        "frac_gt_predecessor_completely_pruned_of_reentries": round(n_comp_pr / max(n_re, 1), 6),
        "frac_gt_predecessor_completely_pruned_of_dormant_present": round(n_comp_pr / max(n_in_dorm, 1), 6),
    }


def _compact_summary(agg: dict[str, Any]) -> dict[str, Any]:
    a = agg["association"]
    c = agg["confidence"]
    ds = agg.get("downstream_spatial", {})
    out: dict[str, Any] = {
        "match_or_seq_count": agg["match_count"],
        "total_reentries": agg["pooled_counts"]["reentries"],
        "f1": a["f1"],
        "precision": a["precision"],
        "recall": a["recall"],
        "false_reentry_rate": a["false_reentry_rate"],
        "missed_reentry_rate": a["missed_reentry_rate"],
        "initial_birth_false_attach_rate": a["initial_birth_false_attach_rate"],
        "assoc_nll_nats": c["assoc_nll_nats"],
        "brier_score": c["brier_score"],
        "ece_10bin": c["ece_10bin"],
    }
    if "b5_negev_mde_m" in ds:
        out["downstream_b5_negev_mde_m"] = ds["b5_negev_mde_m"]
    return out


def main() -> None:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[3]
    cfg_path = repo_root / "research/real_data/configs/week6_identity.json"
    exp_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    norm_root = repo_root / "data/external/normalized"
    cache_dir = norm_root / "week2_cache"
    out_dir = norm_root / "week6_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dfl_matches = exp_cfg["dfl_matches"]
    metrica_matches = exp_cfg["metrica_matches"]
    primary_team_noise = TEAM_NOISE_PRESETS[exp_cfg["primary_team_noise_preset"]]
    ds_stride = int(exp_cfg["downstream_eval_stride"])

    # Locked Week 6 LOMO consensus operating point (zero Metrica tuning!)
    ulp = -3.5
    tau = 0.40

    print(f"[W6.1.1] Step 1: Preparing all 10 Level A matches ({time.perf_counter()-t0:.1f}s)...", flush=True)
    dfl_frags = {
        mid: _prepare_fragmented_match("dfl_idsse", mid, norm_root=norm_root, cache_dir=cache_dir, team_noise=primary_team_noise)
        for mid in dfl_matches
    }
    met_frags = {
        mid: _prepare_fragmented_match("metrica", mid, norm_root=norm_root, cache_dir=cache_dir, team_noise=primary_team_noise)
        for mid in metrica_matches
    }

    r5_base = replace(
        DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"],
        unknown_log_prior=ulp,
        tau_accept=tau,
        legacy_week6_t_cam_alignment=False,
    )
    cfgs_a = {
        "R5_legacy_unpruned_hungarian": replace(r5_base, method_id="R5_legacy_unpruned_hungarian", legacy_unpruned_hungarian=True),
        "R5_consistent_candidate_graph": replace(r5_base, method_id="R5_consistent_candidate_graph", legacy_unpruned_hungarian=False),
    }

    print(f"[W6.1.1] Step 2: Running Level A before/after consistency audit on 7 DFL + 3 Metrica matches ({time.perf_counter()-t0:.1f}s)...", flush=True)
    level_a_results: dict[str, Any] = {}
    for split_name, frags in (("dfl_lomo_7matches", dfl_frags), ("metrica_zero_shot_3matches", met_frags)):
        split_out: dict[str, Any] = {}
        for mname, cfg in cfgs_a.items():
            per_match: list[dict[str, Any]] = []
            diags: list[dict[str, Any]] = []
            for mid, frag_periods in frags.items():
                mm, outs = _eval_method_on_match(
                    frag_periods, cfg, collect_downstream_spatial=True, downstream_eval_stride=ds_stride
                )
                mm["match_id"] = mid
                per_match.append(mm)
                diags.extend(o.jpda_diagnostics for o in outs if o.jpda_diagnostics)
            agg = aggregate_match_association_metrics(per_match)
            split_out[mname] = {
                "summary": _compact_summary(agg),
                "consistency_diagnostics": _merge_consistency_diags(diags),
                "gt_pruning_audit": _merge_gt_pruning_stats(per_match),
                "per_match": [
                    {
                        "match_id": m["match_id"],
                        "reentries": m["counts"]["reentries"],
                        "f1": m["association"]["f1"],
                        "precision": m["association"]["precision"],
                        "recall": m["association"]["recall"],
                        "false_reentry_rate": m["association"]["false_reentry_rate"],
                        "assoc_nll_nats": m["confidence"]["assoc_nll_nats"],
                        "brier_score": m["confidence"]["brier_score"],
                        "n_gt_predecessor_completely_pruned": m["confidence"]["n_gt_predecessor_completely_pruned"],
                        "downstream_b5_negev_mde_m": m.get("downstream_spatial", {}).get("b5_negev_mde_m"),
                    }
                    for m in per_match
                ],
            }
            print(
                f"  [{split_name}] {mname}: F1={agg['association']['f1']['mean']:.4f} "
                f"NLL={agg['confidence']['assoc_nll_nats']['mean']:.4f} "
                f"pruned_sel={split_out[mname]['consistency_diagnostics']['n_legacy_hungarian_selected_pruned_edge']} "
                f"blocked_rows={split_out[mname]['consistency_diagnostics']['n_subthreshold_blocking_rows']} "
                f"gt_pruned={split_out[mname]['gt_pruning_audit']['n_gt_predecessor_completely_pruned']} "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        level_a_results[split_name] = split_out

    # Step 3: Level B (58 geometry-only + top-15 appearance SoccerNet GSR sequences)
    print(f"[W6.1.1] Step 3: Running Level B before/after consistency audit (58 geom + 15 app clips) ({time.perf_counter()-t0:.1f}s)...", flush=True)
    zpath = repo_root / "data/external/soccernet-gsr-2024/valid.zip"
    seqs = list_soccernet_gsr_sequences(zpath)
    geom_base = replace(
        DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"],
        spatial_prior="b2",
        use_team_cue=False,
        unknown_log_prior=-1.5,
        tau_accept=0.65,
    )
    app_base = AssociationConfig(
        method_id="R5_visual_appearance_no_team",
        mode="R5",
        spatial_prior="b2",
        use_team_cue=False,
        use_appearance_cue=True,
        appearance_beta=10.0,
        appearance_neutral_cos=0.72,
        unknown_log_prior=-1.5,
        tau_accept=0.65,
    )

    seq_reentry_counts: list[tuple[str, int]] = []
    b58_metrics: dict[str, list[dict[str, Any]]] = {"legacy": [], "consistent": []}
    b58_diags: dict[str, list[dict[str, Any]]] = {"legacy": [], "consistent": []}
    for idx, seq in enumerate(seqs):
        stream, truth = load_soccernet_gsr_fragmented_sequence(
            zpath, seq, sample_stride=5, extract_appearance=False, expose_annotated_team_diag=False, seed=6201 + idx
        )
        n_re = sum(1 for tr in truth.tracklet_truths.values() if not tr.is_first_appearance)
        seq_reentry_counts.append((seq, n_re))
        if n_re == 0:
            continue
        for tag, leg_flag in (("legacy", True), ("consistent", False)):
            cfg = replace(geom_base, method_id=f"R5_geom_{tag}", legacy_unpruned_hungarian=leg_flag)
            out = run_online_association_period(stream, cfg, collect_downstream_spatial=False)
            b58_metrics[tag].append(evaluate_association_period(out, truth))
            if out.jpda_diagnostics:
                b58_diags[tag].append(out.jpda_diagnostics)

    seq_reentry_counts.sort(key=lambda x: (-x[1], x[0]))
    top15_seqs = [s for s, _ in seq_reentry_counts[:15]]
    b15_metrics: dict[str, list[dict[str, Any]]] = {"legacy": [], "consistent": []}
    b15_diags: dict[str, list[dict[str, Any]]] = {"legacy": [], "consistent": []}
    for idx, seq in enumerate(top15_seqs):
        stream, truth = load_soccernet_gsr_fragmented_sequence(
            zpath, seq, sample_stride=5, extract_appearance=True, expose_annotated_team_diag=False, seed=6301 + idx
        )
        for tag, leg_flag in (("legacy", True), ("consistent", False)):
            cfg = replace(app_base, method_id=f"R5_app_{tag}", legacy_unpruned_hungarian=leg_flag)
            out = run_online_association_period(stream, cfg, collect_downstream_spatial=False)
            b15_metrics[tag].append(evaluate_association_period(out, truth))
            if out.jpda_diagnostics:
                b15_diags[tag].append(out.jpda_diagnostics)

    level_b_results = {
        "all58_geometry_only": {
            f"R5_geom_{tag}": {
                "summary": _compact_summary(aggregate_match_association_metrics(b58_metrics[tag])),
                "consistency_diagnostics": _merge_consistency_diags(b58_diags[tag]),
                "gt_pruning_audit": _merge_gt_pruning_stats(b58_metrics[tag]),
            }
            for tag in ("legacy", "consistent")
        },
        "top15_visual_appearance_no_team": {
            f"R5_app_{tag}": {
                "summary": _compact_summary(aggregate_match_association_metrics(b15_metrics[tag])),
                "consistency_diagnostics": _merge_consistency_diags(b15_diags[tag]),
                "gt_pruning_audit": _merge_gt_pruning_stats(b15_metrics[tag]),
            }
            for tag in ("legacy", "consistent")
        },
    }
    print(
        f"  [Level B 58 geom] consistent F1={level_b_results['all58_geometry_only']['R5_geom_consistent']['summary']['f1']['mean']:.4f} "
        f"pruned_sel={level_b_results['all58_geometry_only']['R5_geom_consistent']['consistency_diagnostics']['n_legacy_hungarian_selected_pruned_edge']} "
        f"blocked={level_b_results['all58_geometry_only']['R5_geom_consistent']['consistency_diagnostics']['n_subthreshold_blocking_rows']} "
        f"gt_pruned={level_b_results['all58_geometry_only']['R5_geom_consistent']['gt_pruning_audit']['n_gt_predecessor_completely_pruned']} "
        f"({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    print(
        f"  [Level B 15 app] consistent F1={level_b_results['top15_visual_appearance_no_team']['R5_app_consistent']['summary']['f1']['mean']:.4f} "
        f"pruned_sel={level_b_results['top15_visual_appearance_no_team']['R5_app_consistent']['consistency_diagnostics']['n_legacy_hungarian_selected_pruned_edge']} "
        f"blocked={level_b_results['top15_visual_appearance_no_team']['R5_app_consistent']['consistency_diagnostics']['n_subthreshold_blocking_rows']} "
        f"gt_pruned={level_b_results['top15_visual_appearance_no_team']['R5_app_consistent']['gt_pruning_audit']['n_gt_predecessor_completely_pruned']} "
        f"({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # Step 4: Pruning computational & statistical sensitivity on DFL-MAT-J03WMX
    print(f"[W6.1.1] Step 4: Pruning sensitivity ablation on DFL-MAT-J03WMX ({time.perf_counter()-t0:.1f}s)...", flush=True)
    j_frag_periods = dfl_frags["DFL-MAT-J03WMX"]
    pruning_sensitivity: dict[str, Any] = {}
    for pname, delta_n, max_e, ex_k in (
        ("default_pruned_d14_m10", 14.0, 10, 6),
        ("relaxed_d25_m15_ex4", 25.0, 15, 4),
        ("unpruned_d1e6_m999_bp_ge4", 1e6, 999, 3),
    ):
        cfg_p = replace(
            r5_base,
            method_id=f"R5_{pname}",
            legacy_unpruned_hungarian=False,
            jpda_prune_delta_nats=delta_n,
            jpda_max_edges_per_row=max_e,
            jpda_exact_max_k=ex_k,
        )
        tp0 = time.perf_counter()
        mm, outs = _eval_method_on_match(j_frag_periods, cfg_p, collect_downstream_spatial=False)
        elapsed_s = time.perf_counter() - tp0
        diags_p = _merge_consistency_diags([o.jpda_diagnostics for o in outs if o.jpda_diagnostics])
        pruning_sensitivity[pname] = {
            "prune_delta_nats": delta_n,
            "max_edges_per_row": max_e,
            "exact_max_k": ex_k,
            "wall_time_s": round(elapsed_s, 3),
            "reentries": mm["counts"]["reentries"],
            "f1": mm["association"]["f1"],
            "precision": mm["association"]["precision"],
            "recall": mm["association"]["recall"],
            "false_reentry_rate": mm["association"]["false_reentry_rate"],
            "assoc_nll_nats": mm["confidence"]["assoc_nll_nats"],
            "brier_score": mm["confidence"]["brier_score"],
            "ece_10bin": mm["confidence"]["ece_10bin"],
            "n_gt_predecessor_completely_pruned": mm["confidence"]["n_gt_predecessor_completely_pruned"],
            "n_pruned_edges_total": diags_p["n_pruned_edges_total"],
            "n_multi_exact": diags_p["n_multi_exact"],
            "n_bp_approx": diags_p["n_bp_approx"],
            "component_size_hist": diags_p["component_size_hist"],
            "max_row_sum_err": diags_p["max_row_sum_err"],
            "max_col_cap_violation": diags_p["max_col_cap_violation"],
        }
        print(
            f"  [J03WMX {pname}] time={elapsed_s:.2f}s F1={mm['association']['f1']:.4f} "
            f"NLL={mm['confidence']['assoc_nll_nats']:.4f} "
            f"gt_pruned={mm['confidence']['n_gt_predecessor_completely_pruned']} "
            f"multi_exact={diags_p['n_multi_exact']} bp={diags_p['n_bp_approx']}",
            flush=True,
        )

    payload = {
        "experiment_id": "week6_1_1_r5_candidate_graph_consistency_audit",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "locked_level_a_params": {"unknown_log_prior": ulp, "tau_accept": tau},
        "locked_level_b_params": {
            "unknown_log_prior": -1.5,
            "tau_accept": 0.65,
            "appearance_beta": 10.0,
            "appearance_neutral_cos": 0.72,
        },
        "level_a": level_a_results,
        "level_b": level_b_results,
        "pruning_sensitivity_j03wmx": pruning_sensitivity,
    }
    out_path = out_dir / "week6_1_1_consistency_audit.json"
    write_json(out_path, payload)
    print(f"[W6.1.1] Audit complete in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
