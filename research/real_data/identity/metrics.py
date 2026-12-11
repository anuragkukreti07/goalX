"""Week 6 evaluation metrics: association quality, confidence calibration, abstention curves,
and downstream full-pitch spatial reconstruction consequences.

Strictly evaluation-only: reads `FragmentationGroundTruth` ONLY here (never inside inference).
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any
import numpy as np

from evaluation.week2_metrics import gaussian_nll_2d
from identity.association import AssociationDecisionRecord, PeriodAssociationOutput
from identity.fragmentation import (
    FragmentationGroundTruth,
    GAP_DURATION_BANDS,
    TrackletBirthTruth,
)
from visibility.visibility_sim import VIS_CAMERA_EXCLUDED


def _is_true_reentry_match(
    dec: AssociationDecisionRecord,
    truth: FragmentationGroundTruth,
) -> tuple[bool, bool, bool]:
    """Classify one decision against FragmentationGroundTruth.

    Returns:
        (is_reentry_event, predicted_link, is_correct_link_or_unknown)
    """
    tmeta = truth.tracklet_truths[dec.tracklet_id]
    is_reentry = not tmeta.is_first_appearance
    pred_link = dec.matched_dormant_identity_id is not None

    if not is_reentry:
        # True initial birth => correct iff algorithm did NOT falsely attach to an existing dormant player
        return False, pred_link, (not pred_link)

    if not pred_link:
        return True, False, False

    # Check if the matched dormant identity's previous tracklet belongs to the SAME true persistent entity
    parent_trk = dec.matched_parent_tracklet_id
    if parent_trk is None:
        return True, True, False
    matched_true_ent = truth.tracklet_to_entity.get(parent_trk)
    return True, True, (matched_true_ent == tmeta.true_entity_id)


def _candidate_list_full(dec: AssociationDecisionRecord) -> list[tuple[int, str, float]]:
    """Return complete candidate marginal distribution (never silently truncated to top-5)."""
    return dec.all_candidate_probs if dec.all_candidate_probs else dec.top_candidates


def _true_candidate_prob(
    dec: AssociationDecisionRecord,
    truth: FragmentationGroundTruth,
) -> tuple[float, int | None]:
    """Return posterior probability assigned to the true outcome (true entity or I_unknown) and rank
    using the COMPLETE candidate distribution (including ranks > 5)."""
    tmeta = truth.tracklet_truths[dec.tracklet_id]
    if tmeta.is_first_appearance:
        return float(np.clip(dec.unknown_prob, 1e-6, 1.0)), 1 if dec.unknown_prob >= dec.best_candidate_prob else 2

    best_rank: int | None = None
    p_true = 0.0
    for rank_idx, (_iid, last_trk, prob) in enumerate(_candidate_list_full(dec), start=1):
        if truth.tracklet_to_entity.get(last_trk) == tmeta.true_entity_id:
            p_true += prob
            if best_rank is None:
                best_rank = rank_idx
    return float(np.clip(p_true, 1e-6, 1.0)), best_rank


def evaluate_association_period(
    output: PeriodAssociationOutput,
    truth: FragmentationGroundTruth,
) -> dict[str, Any]:
    """Compute complete association, confidence, abstention, and downstream spatial metrics for one period."""
    # 1. Re-entry & initial-birth event tallies
    n_births_total = len(output.decisions)
    n_initial_births = 0
    n_initial_correct_new = 0
    n_initial_false_attach = 0

    n_reentries = 0
    n_correct_reentry = 0
    n_false_reentry = 0
    n_missed_reentry = 0  # Abstained / new ID when true entity had been seen before

    top1_correct = 0
    top3_correct = 0
    top5_correct = 0

    # Probabilistic confidence metrics over all events where dormant candidates existed
    # (scored over the complete retained-edge marginal distribution; independent-row pruning diagnostic tracked separately)
    nll_vals: list[float] = []
    brier_vals: list[float] = []
    conf_pairs: list[tuple[float, float]] = []  # (predicted_conf, is_correct) for ECE
    n_true_ranked_gt5 = 0
    n_gt_predecessor_in_dormant = 0
    n_gt_predecessor_edge_pruned = 0
    n_gt_predecessor_completely_pruned = 0
    pruned_masses: list[float] = []
    max_prob_sum_err = 0.0

    # Per-stratum accumulators
    by_gap_band: dict[str, dict[str, int]] = {
        lbl: {"n": 0, "correct": 0, "false": 0, "missed": 0, "top1": 0, "top3": 0}
        for lbl, _, _ in GAP_DURATION_BANDS
    }
    by_gap_cause: dict[str, dict[str, int]] = {}
    by_simultaneous: dict[str, dict[str, int]] = {
        "single (1)": {"n": 0, "correct": 0, "false": 0, "missed": 0},
        "pair (2)": {"n": 0, "correct": 0, "false": 0, "missed": 0},
        "multi (>=3)": {"n": 0, "correct": 0, "false": 0, "missed": 0},
    }
    by_crowd: dict[str, dict[str, int]] = {
        "crowded (<=4m)": {"n": 0, "correct": 0, "false": 0, "missed": 0},
        "moderate (4-10m)": {"n": 0, "correct": 0, "false": 0, "missed": 0},
        "isolated (>10m)": {"n": 0, "correct": 0, "false": 0, "missed": 0},
    }
    by_role: dict[str, dict[str, int]] = {
        "outfield": {"n": 0, "correct": 0, "false": 0, "missed": 0},
        "goalkeeper": {"n": 0, "correct": 0, "false": 0, "missed": 0},
    }

    # For coverage-vs-accuracy curve under varying abstention thresholds tau on re-entry events
    reentry_conf_outcomes: list[tuple[float, bool]] = []
    # Track per-entity recovery time (time until a re-entering entity gets a correct link)
    for dec in output.decisions:
        tmeta = truth.tracklet_truths[dec.tracklet_id]
        is_reentry, pred_link, is_correct = _is_true_reentry_match(dec, truth)

        if not is_reentry:
            n_initial_births += 1
            if is_correct:
                n_initial_correct_new += 1
            else:
                n_initial_false_attach += 1
        else:
            n_reentries += 1
            if pred_link and is_correct:
                n_correct_reentry += 1
            elif pred_link and not is_correct:
                n_false_reentry += 1
            else:
                n_missed_reentry += 1

            p_true, rank_true = _true_candidate_prob(dec, truth)
            if rank_true == 1:
                top1_correct += 1
            if rank_true is not None and rank_true <= 3:
                top3_correct += 1
            if rank_true is not None and rank_true <= 5:
                top5_correct += 1
            if rank_true is not None and rank_true > 5:
                n_true_ranked_gt5 += 1

            # Evaluation-only audit: check whether a dormant predecessor of the true entity was pruned
            pruned_trks = getattr(dec, "pruned_candidate_last_tracklets", []) or []
            gt_in_retained = rank_true is not None
            gt_in_pruned = any(
                truth.tracklet_to_entity.get(pt) == tmeta.true_entity_id
                for pt in pruned_trks
            )
            if gt_in_retained or gt_in_pruned:
                n_gt_predecessor_in_dormant += 1
            if gt_in_pruned:
                n_gt_predecessor_edge_pruned += 1
                if not gt_in_retained:
                    n_gt_predecessor_completely_pruned += 1

            # Coverage-vs-accuracy data: best dormant candidate prob & whether best candidate is true entity
            best_is_true = (
                dec.best_candidate_parent_tracklet_id is not None
                and truth.tracklet_to_entity.get(dec.best_candidate_parent_tracklet_id) == tmeta.true_entity_id
            )
            reentry_conf_outcomes.append((float(dec.best_candidate_prob), bool(best_is_true)))

            # Stratify
            gb = tmeta.gap_band
            if gb in by_gap_band:
                by_gap_band[gb]["n"] += 1
                if pred_link and is_correct:
                    by_gap_band[gb]["correct"] += 1
                elif pred_link:
                    by_gap_band[gb]["false"] += 1
                else:
                    by_gap_band[gb]["missed"] += 1
                if rank_true == 1:
                    by_gap_band[gb]["top1"] += 1
                if rank_true is not None and rank_true <= 3:
                    by_gap_band[gb]["top3"] += 1

            gc_d = by_gap_cause.setdefault(tmeta.gap_cause, {"n": 0, "correct": 0, "false": 0, "missed": 0})
            gc_d["n"] += 1
            if pred_link and is_correct:
                gc_d["correct"] += 1
            elif pred_link:
                gc_d["false"] += 1
            else:
                gc_d["missed"] += 1

            s_k = (
                "single (1)"
                if tmeta.simultaneous_reentries_same_frame <= 1
                else ("pair (2)" if tmeta.simultaneous_reentries_same_frame == 2 else "multi (>=3)")
            )
            by_simultaneous[s_k]["n"] += 1
            if pred_link and is_correct:
                by_simultaneous[s_k]["correct"] += 1
            elif pred_link:
                by_simultaneous[s_k]["false"] += 1
            else:
                by_simultaneous[s_k]["missed"] += 1

            nd = tmeta.nearest_same_team_m
            c_k = "isolated (>10m)" if (nd is None or nd > 10.0) else ("crowded (<=4m)" if nd <= 4.0 else "moderate (4-10m)")
            by_crowd[c_k]["n"] += 1
            if pred_link and is_correct:
                by_crowd[c_k]["correct"] += 1
            elif pred_link:
                by_crowd[c_k]["false"] += 1
            else:
                by_crowd[c_k]["missed"] += 1

            r_k = "goalkeeper" if tmeta.is_goalkeeper else "outfield"
            by_role[r_k]["n"] += 1
            if pred_link and is_correct:
                by_role[r_k]["correct"] += 1
            elif pred_link:
                by_role[r_k]["false"] += 1
            else:
                by_role[r_k]["missed"] += 1

        # Confidence quality over all decisions where >=1 dormant candidate existed (COMPLETE distribution!)
        if dec.n_dormant_candidates > 0:
            full_cands = _candidate_list_full(dec)
            p_true, _ = _true_candidate_prob(dec, truth)
            nll_vals.append(-math.log(p_true))

            # Exact full-distribution entity-grouped multi-class Brier score:
            # sum_{class c} (p_c - 1[c == true_class])^2 = 1 - 2*p_true + sum_c p_c^2
            class_probs: dict[str, float] = {"__UNKNOWN__": float(dec.unknown_prob)}
            for _iid, last_trk, p in full_cands:
                ent_k = truth.tracklet_to_entity.get(last_trk, f"__CAND_{_iid}")
                class_probs[ent_k] = class_probs.get(ent_k, 0.0) + float(p)
            total_mass = sum(class_probs.values())
            max_prob_sum_err = max(max_prob_sum_err, abs(total_mass - 1.0))
            pruned_masses.append(float(getattr(dec, "pruned_mass", 0.0)))
            sum_sq = sum(p * p for p in class_probs.values())
            brier = 1.0 - 2.0 * p_true + sum_sq
            brier_vals.append(max(0.0, float(brier)))
            # Predicted confidence of the chosen action (matched candidate prob or unknown prob)
            conf_pairs.append((float(np.clip(dec.assigned_prob, 0.0, 1.0)), 1.0 if is_correct else 0.0))

    # 2. Global tracklet-to-player identity continuity metrics (ID switches, fragmentation, cluster F1)
    # Count ID switches along each true entity's chronological sequence of tracklets
    entity_tracklets: dict[str, list[TrackletBirthTruth]] = {}
    for tm in truth.tracklet_truths.values():
        entity_tracklets.setdefault(tm.true_entity_id, []).append(tm)

    id_switches = 0
    total_entity_transitions = 0
    entity_unique_assigned_ids: list[int] = []
    for eid, tlist in entity_tracklets.items():
        tlist.sort(key=lambda x: x.birth_frame_index)
        assigned_seq = [output.tracklet_to_assigned_identity[t.tracklet_id] for t in tlist]
        entity_unique_assigned_ids.append(len(set(assigned_seq)))
        for a, b in zip(assigned_seq[:-1], assigned_seq[1:]):
            total_entity_transitions += 1
            if a != b:
                id_switches += 1

    # Tracklet-level association precision / recall / F1:
    # TP = correct re-entry link, FP = false re-entry link + false initial-birth attach,
    # Recall denominator = total true re-entries (correct + false + missed; a false match fails to recall!).
    tp = n_correct_reentry
    fp = n_false_reentry + n_initial_false_attach
    prec = tp / max(tp + fp, 1)
    rec = tp / max(n_reentries, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Majority-vote identity purity across online identity clusters
    total_trks = len(truth.tracklet_to_entity)
    pure_trks = 0
    for _oid, trk_list in output.identity_to_tracklets.items():
        if not trk_list:
            continue
        cnt = Counter(truth.tracklet_to_entity[t] for t in trk_list if t in truth.tracklet_to_entity)
        if cnt:
            pure_trks += cnt.most_common(1)[0][1]
    cluster_purity = pure_trks / max(total_trks, 1)

    # 3. Expected Calibration Error (10 bins)
    ece = float("nan")
    calib_bins: list[dict[str, float | int]] = []
    if conf_pairs:
        confs = np.array([c for c, _ in conf_pairs], dtype=np.float64)
        accs = np.array([a for _, a in conf_pairs], dtype=np.float64)
        ece_acc = 0.0
        for b in range(10):
            lo, hi = b * 0.1, (b + 1) * 0.1
            mask = (confs >= lo) & (confs <= hi if b == 9 else confs < hi)
            cnt = int(np.sum(mask))
            if cnt > 0:
                mc = float(np.mean(confs[mask]))
                ma = float(np.mean(accs[mask]))
                ece_acc += (cnt / len(confs)) * abs(mc - ma)
                calib_bins.append({"bin_lo": lo, "bin_hi": hi, "n": cnt, "mean_conf": round(mc, 4), "emp_acc": round(ma, 4)})
        ece = float(ece_acc)

    # 4. Coverage vs Accuracy curve across abstention thresholds
    cov_acc_curve: list[dict[str, float | int]] = []
    if reentry_conf_outcomes:
        for tau in (0.10, 0.25, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80, 0.90, 0.95):
            accepted = [ok for p, ok in reentry_conf_outcomes if p >= tau]
            cov = len(accepted) / len(reentry_conf_outcomes)
            acc = (sum(1 for x in accepted if x) / len(accepted)) if accepted else float("nan")
            cov_acc_curve.append({
                "tau": tau,
                "n_accepted": len(accepted),
                "coverage": round(cov, 4),
                "accepted_accuracy": round(acc, 4) if math.isfinite(acc) else None,
            })

    # 5. Downstream full-pitch spatial evaluation (Level A where full-pitch GT exists)
    downstream_summary: dict[str, Any] = {}
    if output.downstream_spatial and truth.positions_xy is not None and truth.entity_ids is not None:
        eid_to_col = {eid: idx for idx, eid in enumerate(truth.entity_ids)}
        b2_errs, b5_errs, ne_errs = [], [], []
        b2_nlls, b5_nlls = [], []
        # Separate clean (uncorrupted online identity) vs corrupted (identity experienced >=1 false match!)
        id_is_corrupted: dict[int, bool] = {}
        for oid, tlist in output.identity_to_tracklets.items():
            ents = {truth.tracklet_to_entity[t] for t in tlist if t in truth.tracklet_to_entity}
            id_is_corrupted[oid] = len(ents) > 1

        clean_b5_errs, corrupt_b5_errs = [], []
        clean_ne_errs, corrupt_ne_errs = [], []
        reassoc_b5_errs, fresh_b5_errs = [], []
        n_teammates_list: list[int] = []

        for sr in output.downstream_spatial:
            true_eid = truth.tracklet_to_entity.get(sr.anchor_tracklet_id)
            if true_eid is None or true_eid not in eid_to_col:
                continue
            col = eid_to_col[true_eid]
            t_i = sr.frame_index
            if not bool(truth.gt_available[t_i, col]):
                continue
            # Evaluate on genuinely off-screen targets (`camera_excluded_offscreen`)
            if truth.visibility_categories is not None and truth.visibility_categories[t_i, col] != VIS_CAMERA_EXCLUDED:
                continue
            gt_xy = truth.positions_xy[t_i, col]
            e2 = float(np.linalg.norm(sr.b2_mean_xy - gt_xy))
            e5 = float(np.linalg.norm(sr.b5_mean_xy - gt_xy))
            ene = float(np.linalg.norm(sr.negev_mean_xy - gt_xy))
            b2_errs.append(e2)
            b5_errs.append(e5)
            ne_errs.append(ene)
            b2_nlls.append(float(gaussian_nll_2d(gt_xy, sr.b2_mean_xy, sr.b2_cov_xy)))
            b5_nlls.append(float(gaussian_nll_2d(gt_xy, sr.b5_mean_xy, sr.b5_cov_xy)))
            n_teammates_list.append(sr.n_teammates_used)
            if id_is_corrupted.get(sr.identity_id, False):
                corrupt_b5_errs.append(e5)
                corrupt_ne_errs.append(ene)
            else:
                clean_b5_errs.append(e5)
                clean_ne_errs.append(ene)
            if sr.n_reassociations > 0:
                reassoc_b5_errs.append(e5)
            else:
                fresh_b5_errs.append(e5)

        if b2_errs:
            downstream_summary = {
                "n_offscreen_eval_samples": len(b2_errs),
                "b2_mde_m": round(float(np.mean(b2_errs)), 4),
                "b5_mde_m": round(float(np.mean(b5_errs)), 4),
                "b5_negev_mde_m": round(float(np.mean(ne_errs)), 4),
                "b2_nll_nats": round(float(np.mean(b2_nlls)), 4),
                "b5_nll_nats": round(float(np.mean(b5_nlls)), 4),
                "b5_minus_b2_mde_m": round(float(np.mean(b5_errs) - np.mean(b2_errs)), 4),
                "negev_minus_b2_mde_m": round(float(np.mean(ne_errs) - np.mean(b2_errs)), 4),
                "mean_teammates_available": round(float(np.mean(n_teammates_list)), 3),
                "frac_samples_with_b5_context": round(float(np.mean([1.0 if k >= 2 else 0.0 for k in n_teammates_list])), 4),
                "n_clean_id_samples": len(clean_b5_errs),
                "clean_id_b5_mde_m": round(float(np.mean(clean_b5_errs)), 4) if clean_b5_errs else None,
                "clean_id_negev_mde_m": round(float(np.mean(clean_ne_errs)), 4) if clean_ne_errs else None,
                "n_corrupted_id_samples": len(corrupt_b5_errs),
                "corrupted_id_b5_mde_m": round(float(np.mean(corrupt_b5_errs)), 4) if corrupt_b5_errs else None,
                "corrupted_id_negev_mde_m": round(float(np.mean(corrupt_ne_errs)), 4) if corrupt_ne_errs else None,
                "n_reassociated_id_samples": len(reassoc_b5_errs),
                "reassociated_id_b5_mde_m": round(float(np.mean(reassoc_b5_errs)), 4) if reassoc_b5_errs else None,
            }

    def _finalize_strata(raw: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
        out_s: dict[str, dict[str, Any]] = {}
        for k, v in raw.items():
            n = v["n"]
            if n == 0:
                continue
            d_out: dict[str, Any] = {
                "n": n,
                "correct_rate": round(v["correct"] / n, 4),
                "false_rate": round(v["false"] / n, 4),
                "missed_rate": round(v["missed"] / n, 4),
                "precision": round(v["correct"] / max(v["correct"] + v["false"], 1), 4),
            }
            if "top1" in v:
                d_out["top1_recall"] = round(v["top1"] / n, 4)
                d_out["top3_recall"] = round(v["top3"] / n, 4)
            out_s[k] = d_out
        return out_s

    return {
        "method_id": output.method_id,
        "counts": {
            "total_births": n_births_total,
            "initial_births": n_initial_births,
            "initial_correct_new": n_initial_correct_new,
            "initial_false_attach": n_initial_false_attach,
            "reentries": n_reentries,
            "correct_reentry": n_correct_reentry,
            "false_reentry": n_false_reentry,
            "missed_reentry": n_missed_reentry,
            "id_switches": id_switches,
            "total_entity_transitions": total_entity_transitions,
            "n_true_entities": len(entity_tracklets),
            "n_created_identities": len(output.identity_to_tracklets),
            "duplicate_assignments_same_frame": output.duplicate_assignments_same_frame,
        },
        "association": {
            "correct_reentry_rate": round(n_correct_reentry / max(n_reentries, 1), 4),
            "false_reentry_rate": round(n_false_reentry / max(n_reentries, 1), 4),
            "missed_reentry_rate": round(n_missed_reentry / max(n_reentries, 1), 4),
            "initial_birth_false_attach_rate": round(n_initial_false_attach / max(n_initial_births, 1), 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "top1_recall": round(top1_correct / max(n_reentries, 1), 4),
            "top3_recall": round(top3_correct / max(n_reentries, 1), 4),
            "top5_recall": round(top5_correct / max(n_reentries, 1), 4),
            "id_switch_rate": round(id_switches / max(total_entity_transitions, 1), 4),
            "id_fragmentation_ratio": round(len(output.identity_to_tracklets) / max(len(entity_tracklets), 1), 3),
            "mean_ids_per_true_entity": round(float(np.mean(entity_unique_assigned_ids)) if entity_unique_assigned_ids else 0.0, 3),
            "cluster_purity": round(cluster_purity, 4),
        },
        "confidence": {
            "marginal_distribution_scope": "complete_retained_edges",
            "pruning_mass_diagnostic_kind": "independent_row_softmax_diagnostic_not_exact_joint_posterior",
            "n_scored": len(nll_vals),
            "n_true_ranked_gt5": n_true_ranked_gt5,
            "n_gt_predecessor_in_dormant": n_gt_predecessor_in_dormant,
            "n_gt_predecessor_edge_pruned": n_gt_predecessor_edge_pruned,
            "n_gt_predecessor_completely_pruned": n_gt_predecessor_completely_pruned,
            "frac_gt_predecessor_completely_pruned": round(
                n_gt_predecessor_completely_pruned / max(n_reentries, 1), 6
            ),
            "max_prob_sum_err": round(float(max_prob_sum_err), 8),
            "mean_independent_row_pruned_mass_diag": round(float(np.mean(pruned_masses)), 8) if pruned_masses else 0.0,
            "max_independent_row_pruned_mass_diag": round(float(np.max(pruned_masses)), 8) if pruned_masses else 0.0,
            "mean_pruned_mass": round(float(np.mean(pruned_masses)), 8) if pruned_masses else 0.0,
            "max_pruned_mass": round(float(np.max(pruned_masses)), 8) if pruned_masses else 0.0,
            "assoc_nll_nats": round(float(np.mean(nll_vals)), 4) if nll_vals else None,
            "brier_score": round(float(np.mean(brier_vals)), 4) if brier_vals else None,
            "ece_10bin": round(ece, 4) if math.isfinite(ece) else None,
            "calibration_bins": calib_bins,
            "coverage_vs_accuracy": cov_acc_curve,
        },
        "jpda_diagnostics": output.jpda_diagnostics,
        "by_gap_band": _finalize_strata(by_gap_band),
        "by_gap_cause": _finalize_strata(by_gap_cause),
        "by_simultaneous_reentries": _finalize_strata(by_simultaneous),
        "by_crowd_proximity": _finalize_strata(by_crowd),
        "by_role": _finalize_strata(by_role),
        "downstream_spatial": downstream_summary,
    }


def aggregate_match_association_metrics(per_match_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Match-macro aggregation across matches (mean ± std across matches, plus pooled denominators)."""
    if not per_match_metrics:
        return {}
    n_m = len(per_match_metrics)

    def _agg_section(sec_key: str) -> dict[str, Any]:
        keys = sorted({k for m in per_match_metrics for k in m.get(sec_key, {}).keys()})
        out: dict[str, Any] = {}
        for k in keys:
            vals = [m[sec_key][k] for m in per_match_metrics if k in m.get(sec_key, {}) and isinstance(m[sec_key][k], (int, float)) and math.isfinite(m[sec_key][k])]
            if vals:
                out[k] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=0)), 4),
                }
        return out

    def _agg_nested_strata(sec_key: str) -> dict[str, Any]:
        strata = sorted({s for m in per_match_metrics for s in m.get(sec_key, {}).keys()})
        out: dict[str, Any] = {}
        for s in strata:
            sub_list = [m[sec_key][s] for m in per_match_metrics if s in m.get(sec_key, {})]
            tot_n = sum(int(x.get("n", 0)) for x in sub_list)
            entry: dict[str, Any] = {"total_n": tot_n, "match_count": len(sub_list)}
            for mk in ("correct_rate", "false_rate", "missed_rate", "precision", "top1_recall", "top3_recall"):
                vals = [x[mk] for x in sub_list if mk in x and isinstance(x[mk], (int, float))]
                if vals:
                    entry[mk] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=0)), 4)}
            out[s] = entry
        return out

    pooled_counts: dict[str, int] = {}
    for m in per_match_metrics:
        for k, v in m.get("counts", {}).items():
            if isinstance(v, int):
                pooled_counts[k] = pooled_counts.get(k, 0) + v

    # Aggregate coverage-vs-accuracy curve
    cov_curve: list[dict[str, Any]] = []
    sample_curve = per_match_metrics[0].get("confidence", {}).get("coverage_vs_accuracy", [])
    for idx, pt in enumerate(sample_curve):
        tau = pt["tau"]
        covs = [m["confidence"]["coverage_vs_accuracy"][idx]["coverage"] for m in per_match_metrics if len(m["confidence"]["coverage_vs_accuracy"]) > idx]
        accs = [m["confidence"]["coverage_vs_accuracy"][idx]["accepted_accuracy"] for m in per_match_metrics if len(m["confidence"]["coverage_vs_accuracy"]) > idx and m["confidence"]["coverage_vs_accuracy"][idx]["accepted_accuracy"] is not None]
        cov_curve.append({
            "tau": tau,
            "coverage_mean": round(float(np.mean(covs)), 4) if covs else None,
            "accepted_accuracy_mean": round(float(np.mean(accs)), 4) if accs else None,
        })

    return {
        "match_count": n_m,
        "pooled_counts": pooled_counts,
        "association": _agg_section("association"),
        "confidence": {
            **_agg_section("confidence"),
            "coverage_vs_accuracy": cov_curve,
        },
        "by_gap_band": _agg_nested_strata("by_gap_band"),
        "by_gap_cause": _agg_nested_strata("by_gap_cause"),
        "by_simultaneous_reentries": _agg_nested_strata("by_simultaneous_reentries"),
        "by_crowd_proximity": _agg_nested_strata("by_crowd_proximity"),
        "by_role": _agg_nested_strata("by_role"),
        "downstream_spatial": _agg_section("downstream_spatial"),
    }
