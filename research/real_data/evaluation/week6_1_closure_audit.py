"""Week 6.1 Scientific Closure Audit:
1. Temporal alignment & zero B2 double-counting audit (aligned t_prev filter -> 1-step propagation vs legacy Week 6).
2. Complete candidate-distribution confidence scoring (exact full-distribution NLL/Brier vs legacy top-5 truncation).
3. R5 global bipartite marginal validation (pruning mass loss, component sizes, Williams-Lau BP vs exact vs legacy Sinkhorn).
4. Association-score component ablation (spatial + team pure generative vs kinematic speed / age hazard heuristic terms).
5. Level B grouped 3-fold sequence-level CV sensitivity for appearance_beta & tau_accept (zero train/val sequence overlap).

Preserves all locked Week 0-6 outputs untouched; writes strictly to Git-ignored:
  `data/external/normalized/week6_outputs/week6_1_closure_audit_results.json`
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.week6_benchmark import (
    _eval_method_on_match,
    _prepare_fragmented_match,
)
from identity.association import (
    AssociationConfig,
    DEFAULT_ASSOCIATION_CONFIGS,
    PeriodAssociationOutput,
    _compute_jpda_bipartite_marginals,
    _williams_lau_bp_marginals,
    run_online_association_period,
)
from identity.fragmentation import (
    FragmentationGroundTruth,
    TEAM_NOISE_PRESETS,
)
from identity.metrics import (
    aggregate_match_association_metrics,
    evaluate_association_period,
)
from identity.soccernet_level_b import (
    list_soccernet_gsr_sequences,
    load_soccernet_gsr_fragmented_sequence,
)
from loaders.common_schema import write_json


def _legacy_top5_nll_brier(outputs: list[PeriodAssociationOutput], truths: list[FragmentationGroundTruth]) -> dict[str, Any]:
    """Replicate Week 6's original top-5-only confidence evaluation strictly to measure exact truncation bias."""
    nll_top5, brier_top5 = [], []
    nll_full, brier_full = [], []
    n_gt5 = 0
    for out, truth in zip(outputs, truths):
        for dec in out.decisions:
            if dec.n_dormant_candidates <= 0:
                continue
            tm = truth.tracklet_truths[dec.tracklet_id]
            # Top-5 truncated
            if tm.is_first_appearance:
                p5 = float(np.clip(dec.unknown_prob, 1e-6, 1.0))
                pf = p5
            else:
                p5 = sum(p for _, trk, p in dec.top_candidates if truth.tracklet_to_entity.get(trk) == tm.true_entity_id)
                p5 = float(np.clip(p5, 1e-6, 1.0))
                full_c = dec.all_candidate_probs if dec.all_candidate_probs else dec.top_candidates
                pf = 0.0
                rk_first = None
                for rk, (_, trk, p) in enumerate(full_c, start=1):
                    if truth.tracklet_to_entity.get(trk) == tm.true_entity_id:
                        pf += p
                        if rk_first is None:
                            rk_first = rk
                if rk_first is not None and rk_first > 5:
                    n_gt5 += 1
                pf = float(np.clip(pf, 1e-6, 1.0))

            nll_top5.append(-math.log(p5))
            nll_full.append(-math.log(pf))
            b5 = 1.0 - 2.0 * p5 + dec.unknown_prob ** 2 + sum(p * p for _, _, p in dec.top_candidates)
            brier_top5.append(max(0.0, float(b5)))
            full_c = dec.all_candidate_probs if dec.all_candidate_probs else dec.top_candidates
            class_p: dict[str, float] = {"__UNKNOWN__": float(dec.unknown_prob)}
            for _iid, trk, p in full_c:
                ek = truth.tracklet_to_entity.get(trk, f"__C_{_iid}")
                class_p[ek] = class_p.get(ek, 0.0) + float(p)
            bf = 1.0 - 2.0 * pf + sum(p * p for p in class_p.values())
            brier_full.append(max(0.0, float(bf)))
    return {
        "n_scored": len(nll_full),
        "n_true_ranked_gt5": n_gt5,
        "top5_truncated_nll_nats": round(float(np.mean(nll_top5)), 4) if nll_top5 else None,
        "full_dist_nll_nats": round(float(np.mean(nll_full)), 4) if nll_full else None,
        "nll_truncation_bias_nats": round(float(np.mean(nll_top5) - np.mean(nll_full)), 5) if nll_full else None,
        "top5_truncated_brier": round(float(np.mean(brier_top5)), 5) if brier_top5 else None,
        "full_dist_brier": round(float(np.mean(brier_full)), 5) if brier_full else None,
        "brier_truncation_bias": round(float(np.mean(brier_top5) - np.mean(brier_full)), 6) if brier_full else None,
    }


def _legacy_sinkhorn_marginals(ll_sub: np.ndarray, unk_sub: np.ndarray, n_iters: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """Original Week 6 Sinkhorn loop (kept purely for Audit 3 constraint-violation comparison)."""
    kc, mc = ll_sub.shape
    row_max = np.maximum(np.max(ll_sub, axis=1), unk_sub)
    mat = np.zeros((kc, mc + kc), dtype=np.float64)
    for li in range(kc):
        sh = float(row_max[li])
        mat[li, mc + li] = math.exp(max(float(unk_sub[li]) - sh, -700.0))
        for j in range(mc):
            mat[li, j] = math.exp(max(float(ll_sub[li, j]) - sh, -700.0))
    for _ in range(n_iters):
        rs = np.sum(mat, axis=1, keepdims=True)
        mat = mat / np.maximum(rs, 1e-12)
        cs = np.sum(mat[:, :mc], axis=0)
        over = cs > 1.0
        if np.any(over):
            mat[:, :mc][:, over] /= cs[over][None, :]
    rs = np.sum(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(rs, 1e-12)
    return mat[:, :mc], np.array([mat[li, mc + li] for li in range(kc)], dtype=np.float64)


def _run_synthetic_bipartite_audit() -> dict[str, Any]:
    """Compare Exact Enumeration vs Williams-Lau BP vs Legacy Sinkhorn on synthetic competing components."""
    rng = np.random.default_rng(6130)
    results: dict[str, Any] = {}
    for regime, shape, sparse in (
        ("sparse_4x4", (4, 4), True),
        ("dense_4x4", (4, 4), False),
        ("dense_5x4", (5, 4), False),
        ("large_competing_10x7", (10, 7), False),
    ):
        kc, mc = shape
        bp_row_errs, bp_col_viols, bp_mean_diffs, bp_max_diffs, bp_map_agree = [], [], [], [], []
        sk_row_errs, sk_col_viols, sk_mean_diffs, sk_max_diffs = [], [], [], []
        n_trials = 25
        for _ in range(n_trials):
            if sparse:
                ll = np.full((kc, mc), -25.0)
                for r in range(kc):
                    ll[r, r % mc] = rng.normal(-3.0, 0.8)
                    ll[r, (r + 1) % mc] = rng.normal(-4.0, 0.8)
            else:
                ll = rng.normal(-3.0, 2.0, size=(kc, mc))
            unk = np.full(kc, -7.5)

            m_bp, u_bp = _williams_lau_bp_marginals(ll, unk, n_iters=60)
            bp_row_errs.append(float(np.max(np.abs((m_bp.sum(1) + u_bp) - 1.0))))
            bp_col_viols.append(float(np.max(np.maximum(0.0, m_bp.sum(0) - 1.0))))

            m_sk, u_sk = _legacy_sinkhorn_marginals(ll, unk, n_iters=25)
            sk_row_errs.append(float(np.max(np.abs((m_sk.sum(1) + u_sk) - 1.0))))
            sk_col_viols.append(float(np.max(np.maximum(0.0, m_sk.sum(0) - 1.0))))

            if kc <= 5:
                m_ex, _ = _compute_jpda_bipartite_marginals(ll, unk, exact_max_k=6, prune_delta_nats=50.0, max_edges_per_row=20)
                bp_mean_diffs.append(float(np.mean(np.abs(m_bp - m_ex))))
                bp_max_diffs.append(float(np.max(np.abs(m_bp - m_ex))))
                bp_map_agree.append(float(np.mean(np.argmax(m_bp, axis=1) == np.argmax(m_ex, axis=1))))
                sk_mean_diffs.append(float(np.mean(np.abs(m_sk - m_ex))))
                sk_max_diffs.append(float(np.max(np.abs(m_sk - m_ex))))

        entry: dict[str, Any] = {
            "n_trials": n_trials,
            "williams_lau_bp": {
                "max_row_sum_err": float(f"{max(bp_row_errs):.3e}"),
                "max_col_cap_violation": float(f"{max(bp_col_viols):.3e}"),
            },
            "legacy_sinkhorn": {
                "max_row_sum_err": float(f"{max(sk_row_errs):.3e}"),
                "max_col_cap_violation": round(float(max(sk_col_viols)), 5),
                "mean_col_cap_violation": round(float(np.mean(sk_col_viols)), 5),
            },
        }
        if bp_mean_diffs:
            entry["williams_lau_bp"]["mean_abs_err_vs_exact"] = round(float(np.mean(bp_mean_diffs)), 5)
            entry["williams_lau_bp"]["max_abs_err_vs_exact"] = round(float(np.max(bp_max_diffs)), 5)
            entry["williams_lau_bp"]["map_argmax_agreement"] = round(float(np.mean(bp_map_agree)), 4)
            entry["legacy_sinkhorn"]["mean_abs_err_vs_exact"] = round(float(np.mean(sk_mean_diffs)), 5)
            entry["legacy_sinkhorn"]["max_abs_err_vs_exact"] = round(float(np.max(sk_max_diffs)), 5)
        results[regime] = entry
    return results


def _merge_jpda_diags(diags_list: list[dict[str, Any]]) -> dict[str, Any]:
    agg: dict[str, Any] = {
        "n_events_total": 0,
        "n_rows_total": 0,
        "n_rows_gt5_viable": 0,
        "pruned_mass_sum": 0.0,
        "max_pruned_mass_row": 0.0,
        "component_size_hist": {},
        "n_single_exact": 0,
        "n_multi_exact": 0,
        "n_bp_approx": 0,
        "max_row_sum_err": 0.0,
        "max_col_cap_violation": 0.0,
    }
    for d in diags_list:
        if not d:
            continue
        agg["n_events_total"] += int(d["n_events_total"])
        agg["n_rows_total"] += int(d["n_rows_total"])
        agg["n_rows_gt5_viable"] += int(d["n_rows_gt5_viable"])
        agg["pruned_mass_sum"] += float(d["pruned_mass_sum"])
        agg["max_pruned_mass_row"] = max(agg["max_pruned_mass_row"], float(d["max_pruned_mass_row"]))
        for k, v in d["component_size_hist"].items():
            agg["component_size_hist"][k] = agg["component_size_hist"].get(k, 0) + int(v)
        agg["n_single_exact"] += int(d["n_single_exact"])
        agg["n_multi_exact"] += int(d["n_multi_exact"])
        agg["n_bp_approx"] += int(d["n_bp_approx"])
        agg["max_row_sum_err"] = max(agg["max_row_sum_err"], float(d["max_row_sum_err"]))
        agg["max_col_cap_violation"] = max(agg["max_col_cap_violation"], float(d["max_col_cap_violation"]))
    agg["frac_rows_gt5_viable"] = round(agg["n_rows_gt5_viable"] / max(agg["n_rows_total"], 1), 5)
    agg["mean_pruned_mass_per_row"] = round(agg["pruned_mass_sum"] / max(agg["n_rows_total"], 1), 8)
    agg["max_pruned_mass_row"] = round(agg["max_pruned_mass_row"], 6)
    return agg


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

    # Locked Week 6 LOMO consensus hyperparameters (zero Metrica tuning!)
    ulp = -3.5
    tau = 0.40

    print("[W6.1] Step 1: Running synthetic exact-vs-BP-vs-Sinkhorn bipartite audit...", flush=True)
    synthetic_bipartite = _run_synthetic_bipartite_audit()

    print(f"[W6.1] Step 2: Preparing all 10 Level A matches ({time.perf_counter()-t0:.1f}s)...", flush=True)
    dfl_frags = {
        mid: _prepare_fragmented_match("dfl_idsse", mid, norm_root=norm_root, cache_dir=cache_dir, team_noise=primary_team_noise)
        for mid in dfl_matches
    }
    met_frags = {
        mid: _prepare_fragmented_match("metrica", mid, norm_root=norm_root, cache_dir=cache_dir, team_noise=primary_team_noise)
        for mid in metrica_matches
    }

    # --- Audits 1, 2, 3 across ALL 10 Matches ---
    print(f"[W6.1] Step 3: Audits 1-3 across all 10 matches: R5_aligned vs R5_legacy vs R4_aligned ({time.perf_counter()-t0:.1f}s)...", flush=True)
    cfgs_10m = {
        "R5_w6_1_aligned_full_dist": replace(
            DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"],
            method_id="R5_w6_1_aligned_full_dist",
            unknown_log_prior=ulp, tau_accept=tau,
            legacy_week6_t_cam_alignment=False,
        ),
        "R5_legacy_w6_alignment_diag": replace(
            DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"],
            method_id="R5_legacy_w6_alignment_diag",
            unknown_log_prior=ulp, tau_accept=tau,
            legacy_week6_t_cam_alignment=True,
        ),
        "R4_w6_1_aligned_full_dist": replace(
            DEFAULT_ASSOCIATION_CONFIGS["R4_probabilistic_unknown"],
            method_id="R4_w6_1_aligned_full_dist",
            unknown_log_prior=ulp, tau_accept=tau,
            legacy_week6_t_cam_alignment=False,
        ),
    }

    dfl_pm: dict[str, dict[str, Any]] = {k: {} for k in cfgs_10m}
    met_pm: dict[str, dict[str, Any]] = {k: {} for k in cfgs_10m}
    trunc_bias_dfl: list[dict[str, Any]] = []
    trunc_bias_met: list[dict[str, Any]] = []
    jpda_diags_dfl: list[dict[str, Any]] = []
    jpda_diags_met: list[dict[str, Any]] = []

    for mid in dfl_matches:
        for mname, cfg in cfgs_10m.items():
            m_res, outs = _eval_method_on_match(dfl_frags[mid], cfg, collect_downstream_spatial=True, downstream_eval_stride=ds_stride)
            dfl_pm[mname][mid] = m_res
            if mname == "R5_w6_1_aligned_full_dist":
                trunc_bias_dfl.append({"match_id": mid, **_legacy_top5_nll_brier(outs, [t for _, t in dfl_frags[mid]])})
                jpda_diags_dfl.extend([o.jpda_diagnostics for o in outs if o.jpda_diagnostics])

    for mid in metrica_matches:
        for mname, cfg in cfgs_10m.items():
            m_res, outs = _eval_method_on_match(met_frags[mid], cfg, collect_downstream_spatial=True, downstream_eval_stride=ds_stride)
            met_pm[mname][mid] = m_res
            if mname == "R5_w6_1_aligned_full_dist":
                trunc_bias_met.append({"match_id": mid, **_legacy_top5_nll_brier(outs, [t for _, t in met_frags[mid]])})
                jpda_diags_met.extend([o.jpda_diagnostics for o in outs if o.jpda_diagnostics])

    dfl_agg = {k: aggregate_match_association_metrics(list(dfl_pm[k].values())) for k in cfgs_10m}
    met_agg = {k: aggregate_match_association_metrics(list(met_pm[k].values())) for k in cfgs_10m}

    # --- Audit 3 Sensitivity (Pruning threshold & max edges on DFL-MAT-J03WMX) ---
    print(f"[W6.1] Step 4: Audit 3 pruning sensitivity & Audit 4 score ablations ({time.perf_counter()-t0:.1f}s)...", flush=True)
    ab_mid = "DFL-MAT-J03WMX"
    pruning_sensitivity: dict[str, Any] = {}
    for pname, delta_n, max_e, bp_it in (
        ("strict_delta8_e5", 8.0, 5, 60),
        ("default_delta14_e10", 14.0, 10, 60),
        ("wide_delta22_e15", 22.0, 15, 60),
    ):
        c_p = replace(
            cfgs_10m["R5_w6_1_aligned_full_dist"],
            method_id=f"R5_{pname}",
            jpda_prune_delta_nats=delta_n,
            jpda_max_edges_per_row=max_e,
            jpda_bp_iters=bp_it,
        )
        m_res, outs = _eval_method_on_match(dfl_frags[ab_mid], c_p, collect_downstream_spatial=False)
        pruning_sensitivity[pname] = {
            "association": m_res["association"],
            "confidence": {k: m_res["confidence"].get(k) for k in ("assoc_nll_nats", "brier_score", "ece_10bin", "n_true_ranked_gt5", "max_prob_sum_err")},
            "jpda_diagnostics": _merge_jpda_diags([o.jpda_diagnostics for o in outs if o.jpda_diagnostics]),
        }

    # --- Audit 4: Association-Score Component Ablations (DFL-MAT-J03WMX + 3 Metrica Zero-Shot) ---
    score_ablation_cfgs = {
        "full_heuristic_score": cfgs_10m["R5_w6_1_aligned_full_dist"],
        "no_kinematic_speed_penalty": replace(
            cfgs_10m["R5_w6_1_aligned_full_dist"],
            method_id="R5_no_kin_pen", use_kinematic_speed_penalty=False,
        ),
        "no_age_hazard_penalty": replace(
            cfgs_10m["R5_w6_1_aligned_full_dist"],
            method_id="R5_no_age_pen", use_age_hazard_penalty=False,
        ),
        "pure_spatial_plus_team": replace(
            cfgs_10m["R5_w6_1_aligned_full_dist"],
            method_id="R5_pure_spatial_team", use_kinematic_speed_penalty=False, use_age_hazard_penalty=False,
        ),
    }
    score_ab_j03wmx: dict[str, Any] = {}
    score_ab_metrica_pm: dict[str, list[dict[str, Any]]] = {k: [] for k in score_ablation_cfgs}
    for sname, scfg in score_ablation_cfgs.items():
        m_j, _ = _eval_method_on_match(dfl_frags[ab_mid], scfg, collect_downstream_spatial=True, downstream_eval_stride=ds_stride)
        score_ab_j03wmx[sname] = {
            "association": m_j["association"],
            "confidence": {k: m_j["confidence"][k] for k in ("assoc_nll_nats", "brier_score", "ece_10bin")},
            "downstream_spatial": m_j["downstream_spatial"],
        }
        for mid in metrica_matches:
            m_m, _ = _eval_method_on_match(met_frags[mid], scfg, collect_downstream_spatial=True, downstream_eval_stride=ds_stride)
            score_ab_metrica_pm[sname].append(m_m)
    score_ab_metrica = {k: aggregate_match_association_metrics(v) for k, v in score_ab_metrica_pm.items()}

    # --- Audit 6: Level B SoccerNet GSR Full-Distribution Verification + 3-Fold Grouped Sequence CV ---
    print(f"[W6.1] Step 5: Audit 6 Level B 3-fold grouped sequence CV & full-distribution check ({time.perf_counter()-t0:.1f}s)...", flush=True)
    zpath = repo_root / "data/external/soccernet-gsr-2024/valid.zip"
    w6b_locked = json.loads((out_dir / "week6_level_b_soccernet_results.json").read_text(encoding="utf-8"))
    top15_seqs = w6b_locked["top15_sequences"]

    # Decode the 15 real 1080p broadcast clips ONCE
    loaded_top15: dict[str, tuple[Any, FragmentationGroundTruth]] = {}
    for idx, seq in enumerate(top15_seqs):
        loaded_top15[seq] = load_soccernet_gsr_fragmented_sequence(
            zpath, seq, sample_stride=5, extract_appearance=True, expose_annotated_team_diag=False, seed=6301 + idx
        )

    # Full-distribution vs top-5 truncation audit on the 15 real broadcast clips at Week 6 default params
    cfg_b_geom = replace(
        DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"],
        method_id="R5_geom_w6_1", spatial_prior="b2", use_team_cue=False, unknown_log_prior=-1.5, tau_accept=0.65,
    )
    cfg_b_app = AssociationConfig(
        method_id="R5_visual_app_w6_1", mode="R5", spatial_prior="b2", use_team_cue=False,
        use_appearance_cue=True, appearance_beta=10.0, appearance_neutral_cos=0.72,
        unknown_log_prior=-1.5, tau_accept=0.65,
    )
    b_geom_metrics, b_app_metrics = [], []
    b_app_outs, b_app_truths = [], []
    for seq in top15_seqs:
        st, tr = loaded_top15[seq]
        og = run_online_association_period(st, cfg_b_geom, collect_downstream_spatial=False)
        oa = run_online_association_period(st, cfg_b_app, collect_downstream_spatial=False)
        b_geom_metrics.append(evaluate_association_period(og, tr))
        b_app_metrics.append(evaluate_association_period(oa, tr))
        b_app_outs.append(oa)
        b_app_truths.append(tr)

    level_b_trunc_audit = _legacy_top5_nll_brier(b_app_outs, b_app_truths)

    # 3-Fold Grouped Sequence-Level CV (5 sequences per fold, zero sequence overlap between train & val!)
    folds = [top15_seqs[0:5], top15_seqs[5:10], top15_seqs[10:15]]
    beta_grid = [4.0, 8.0, 10.0, 14.0]
    tau_grid_b = [0.45, 0.55, 0.65, 0.75]

    # Pre-evaluate every (seq, beta, tau) cleanly
    seq_grid: dict[tuple[str, float, float], dict[str, Any]] = {}
    for beta in beta_grid:
        for tb in tau_grid_b:
            c_try = AssociationConfig(
                method_id=f"R5_app_b{beta}_t{tb}", mode="R5", spatial_prior="b2", use_team_cue=False,
                use_appearance_cue=True, appearance_beta=beta, appearance_neutral_cos=0.72,
                unknown_log_prior=-1.5, tau_accept=tb,
            )
            for seq in top15_seqs:
                st, tr = loaded_top15[seq]
                out = run_online_association_period(st, c_try, collect_downstream_spatial=False)
                seq_grid[(seq, beta, tb)] = evaluate_association_period(out, tr)

    cv_fold_selections = []
    cv_heldout_by_f1: list[dict[str, Any]] = []
    cv_heldout_by_nll: list[dict[str, Any]] = []
    for f_idx, val_seqs in enumerate(folds):
        tr_seqs = [s for s in top15_seqs if s not in val_seqs]
        # Criterion 1: select (beta, tau) maximizing train-only F1
        best_f1_pair = max(
            [(b, t) for b in beta_grid for t in tau_grid_b],
            key=lambda bt: float(np.mean([seq_grid[(s, bt[0], bt[1])]["association"]["f1"] for s in tr_seqs])),
        )
        # Criterion 2: select beta minimizing train-only NLL (at fixed conservative tau=0.65)
        best_beta_nll = min(
            beta_grid,
            key=lambda b: float(np.mean([seq_grid[(s, b, 0.65)]["confidence"]["assoc_nll_nats"] for s in tr_seqs])),
        )
        cv_fold_selections.append({
            "fold": f_idx + 1,
            "val_sequences": val_seqs,
            "selected_by_train_f1": {"appearance_beta": best_f1_pair[0], "tau_accept": best_f1_pair[1]},
            "selected_by_train_nll_at_tau065": {"appearance_beta": best_beta_nll, "tau_accept": 0.65},
        })
        for s in val_seqs:
            cv_heldout_by_f1.append(seq_grid[(s, best_f1_pair[0], best_f1_pair[1])])
            cv_heldout_by_nll.append(seq_grid[(s, best_beta_nll, 0.65)])

    # Also summarize marginal sensitivity grid across all 15 clips (for reporting trade-offs transparently)
    sensitivity_grid_summary = {}
    for beta in beta_grid:
        for tb in tau_grid_b:
            agg_g = aggregate_match_association_metrics([seq_grid[(s, beta, tb)] for s in top15_seqs])
            sensitivity_grid_summary[f"beta={beta}_tau={tb}"] = {
                "f1": agg_g["association"]["f1"]["mean"],
                "precision": agg_g["association"]["precision"]["mean"],
                "recall": agg_g["association"]["recall"]["mean"],
                "false_rate": agg_g["association"]["false_reentry_rate"]["mean"],
                "missed_rate": agg_g["association"]["missed_reentry_rate"]["mean"],
                "nll": agg_g["confidence"]["assoc_nll_nats"]["mean"],
            }

    payload = {
        "experiment_id": "goalx_week6_1_scientific_closure_audit_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "locked_week6_preserved": True,
        "audit1_2_temporal_alignment_and_full_dist_10m": {
            "dfl_lomo_7m": dfl_agg,
            "metrica_zero_shot_3m": met_agg,
            "top5_truncation_bias_dfl_per_match": trunc_bias_dfl,
            "top5_truncation_bias_metrica_per_match": trunc_bias_met,
            "top5_truncation_bias_summary": {
                "dfl_total_true_ranked_gt5": sum(x["n_true_ranked_gt5"] for x in trunc_bias_dfl),
                "dfl_mean_nll_truncation_bias_nats": round(float(np.mean([x["nll_truncation_bias_nats"] for x in trunc_bias_dfl])), 5),
                "dfl_mean_brier_truncation_bias": round(float(np.mean([x["brier_truncation_bias"] for x in trunc_bias_dfl])), 6),
                "metrica_total_true_ranked_gt5": sum(x["n_true_ranked_gt5"] for x in trunc_bias_met),
                "metrica_mean_nll_truncation_bias_nats": round(float(np.mean([x["nll_truncation_bias_nats"] for x in trunc_bias_met])), 5),
                "metrica_mean_brier_truncation_bias": round(float(np.mean([x["brier_truncation_bias"] for x in trunc_bias_met])), 6),
            },
        },
        "audit3_r5_bipartite_marginals": {
            "dfl_7m_jpda_telemetry": _merge_jpda_diags(jpda_diags_dfl),
            "metrica_3m_jpda_telemetry": _merge_jpda_diags(jpda_diags_met),
            "j03wmx_pruning_sensitivity": pruning_sensitivity,
            "synthetic_exact_vs_bp_vs_legacy_sinkhorn": synthetic_bipartite,
        },
        "audit4_association_score_ablations": {
            "j03wmx": score_ab_j03wmx,
            "metrica_3m_zero_shot": score_ab_metrica,
        },
        "audit6_level_b_grouped_cv_and_full_dist": {
            "selection_note": "Top 15 SoccerNet GSR sequences were selected by re-entry count (NOT randomly sampled); 3-fold grouped CV splits those 15 clips into 3 disjoint 5-clip validation folds with zero sequence overlap.",
            "top15_full_dist_geom": aggregate_match_association_metrics(b_geom_metrics),
            "top15_full_dist_visual_app_default": aggregate_match_association_metrics(b_app_metrics),
            "top15_top5_truncation_bias": level_b_trunc_audit,
            "grouped_3fold_cv_selections": cv_fold_selections,
            "grouped_3fold_cv_heldout_by_train_f1": aggregate_match_association_metrics(cv_heldout_by_f1),
            "grouped_3fold_cv_heldout_by_train_nll_tau065": aggregate_match_association_metrics(cv_heldout_by_nll),
            "sensitivity_grid_15_clips": sensitivity_grid_summary,
        },
    }

    out_file = out_dir / "week6_1_closure_audit_results.json"
    write_json(out_file, payload)
    print(f"[W6.1] Closure audit complete in {payload['elapsed_s']:.1f}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
