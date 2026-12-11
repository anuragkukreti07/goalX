"""Week 6 Level B Benchmark: Real Broadcast Visible-Player Tracking & Appearance-Assisted Re-Entry.

Evaluates on REAL 1080p broadcast sequences from `data/external/soccernet-gsr-2024/valid.zip`:
1. Full 58-sequence geometry-only benchmark (R0, R1, R2, R4, R5 — zero team labels, zero appearance).
2. 15-sequence real-broadcast appearance study (top 15 sequences by real re-entry count; ~350+ real
   re-entry events, 2,250 decoded 1080p RGB frames) comparing strictly separated:
   - Geometry-only (R1, R4, R5_geom)
   - Real causal visual appearance-assisted (R5_visual_app, ZERO ground-truth team labels!)
   - Annotated-team diagnostic (R5_annotated_team_diag, explicitly tagged diagnostic).

Outputs strictly to Git-ignored `data/external/normalized/week6_outputs/week6_level_b_soccernet_results.json`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from identity.association import (
    AssociationConfig,
    DEFAULT_ASSOCIATION_CONFIGS,
    run_online_association_period,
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


def main() -> None:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[3]
    zpath = repo_root / "data/external/soccernet-gsr-2024/valid.zip"
    out_dir = repo_root / "data/external/normalized/week6_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    seqs = list_soccernet_gsr_sequences(zpath)
    print(f"[W6-B] Found {len(seqs)} real SoccerNet GSR validation sequences in {zpath.name}", flush=True)

    # 1. Full 58-sequence geometry-only evaluation (zero team labels, zero synthetic camera frustum)
    geom_cfgs = {
        "R0_no_reentry": DEFAULT_ASSOCIATION_CONFIGS["R0_no_reentry"],
        "R1_nearest_position": DEFAULT_ASSOCIATION_CONFIGS["R1_nearest_position"],
        "R2_mahalanobis_b2": replace(
            DEFAULT_ASSOCIATION_CONFIGS["R2_mahalanobis_b5_negev"],
            method_id="R2_mahalanobis_b2", spatial_prior="b2", use_team_cue=False,
        ),
        "R4_probabilistic_unknown_geom": replace(
            DEFAULT_ASSOCIATION_CONFIGS["R4_probabilistic_unknown"],
            method_id="R4_probabilistic_unknown_geom", spatial_prior="b2", use_team_cue=False,
            unknown_log_prior=-1.5, tau_accept=0.65,
        ),
        "R5_global_bipartite_geom": replace(
            DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"],
            method_id="R5_global_bipartite_geom", spatial_prior="b2", use_team_cue=False,
            unknown_log_prior=-1.5, tau_accept=0.65,
        ),
    }

    all58_per_seq: dict[str, list[dict[str, Any]]] = {k: [] for k in geom_cfgs}
    seq_reentry_counts: list[tuple[str, int]] = []
    for idx, seq in enumerate(seqs):
        stream, truth = load_soccernet_gsr_fragmented_sequence(
            zpath, seq, sample_stride=5, extract_appearance=False, expose_annotated_team_diag=False, seed=6201 + idx
        )
        n_re = sum(1 for tr in truth.tracklet_truths.values() if not tr.is_first_appearance)
        seq_reentry_counts.append((seq, n_re))
        if n_re == 0:
            continue
        for mname, cfg in geom_cfgs.items():
            out = run_online_association_period(stream, cfg, collect_downstream_spatial=False)
            all58_per_seq[mname].append(evaluate_association_period(out, truth))

    all58_summary = {k: aggregate_match_association_metrics(v) for k, v in all58_per_seq.items()}
    print(f"[W6-B] Completed 58-sequence geometry-only pass ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Top-15 real-broadcast sequences with real 1080p RGB causal appearance descriptors!
    seq_reentry_counts.sort(key=lambda x: (-x[1], x[0]))
    top15_seqs = [s for s, _ in seq_reentry_counts[:15]]
    print(f"[W6-B] Extracting real 1080p RGB crops for top-15 sequences: {top15_seqs}", flush=True)

    top15_cfgs = {
        "R0_no_reentry": geom_cfgs["R0_no_reentry"],
        "R1_nearest_position": geom_cfgs["R1_nearest_position"],
        "R4_probabilistic_unknown_geom": geom_cfgs["R4_probabilistic_unknown_geom"],
        "R5_global_bipartite_geom": geom_cfgs["R5_global_bipartite_geom"],
        "R5_visual_appearance_no_team": AssociationConfig(
            method_id="R5_visual_appearance_no_team",
            mode="R5",
            spatial_prior="b2",
            use_team_cue=False,
            use_appearance_cue=True,
            appearance_beta=10.0,
            appearance_neutral_cos=0.72,
            unknown_log_prior=-1.5,
            tau_accept=0.65,
        ),
        "R5_geom_plus_annotated_team_diag": AssociationConfig(
            method_id="R5_geom_plus_annotated_team_diag",
            mode="R5",
            spatial_prior="b5",
            use_team_cue=True,
            assumed_team_flip_prob=0.05,
            use_appearance_cue=False,
            unknown_log_prior=-1.5,
            tau_accept=0.65,
        ),
        "R5_visual_app_plus_annotated_team_diag": AssociationConfig(
            method_id="R5_visual_app_plus_annotated_team_diag",
            mode="R5",
            spatial_prior="b5",
            use_team_cue=True,
            assumed_team_flip_prob=0.05,
            use_appearance_cue=True,
            appearance_beta=10.0,
            appearance_neutral_cos=0.72,
            unknown_log_prior=-1.5,
            tau_accept=0.65,
        ),
    }

    top15_per_seq: dict[str, dict[str, Any]] = {k: {} for k in top15_cfgs}
    for idx, seq in enumerate(top15_seqs):
        # Stream without annotated team labels (for strictly visual/geometric methods)
        s_vis, t_vis = load_soccernet_gsr_fragmented_sequence(
            zpath, seq, sample_stride=5, extract_appearance=True, expose_annotated_team_diag=False, seed=6301 + idx
        )
        # Stream with annotated team diagnostic (same seed -> identical anonymous tracklet IDs!)
        s_diag, t_diag = load_soccernet_gsr_fragmented_sequence(
            zpath, seq, sample_stride=5, extract_appearance=True, expose_annotated_team_diag=True, seed=6301 + idx
        )
        for mname, cfg in top15_cfgs.items():
            use_diag = "annotated_team_diag" in mname
            st, tr = (s_diag, t_diag) if use_diag else (s_vis, t_vis)
            out = run_online_association_period(st, cfg, collect_downstream_spatial=False)
            top15_per_seq[mname][seq] = evaluate_association_period(out, tr)

    top15_summary = {
        k: aggregate_match_association_metrics(list(v.values()))
        for k, v in top15_per_seq.items()
    }

    # Paired visual appearance vs geometry-only across the 15 real broadcast sequences
    paired_app_vs_geom = {}
    for sec, metric, hi in (
        ("association", "f1", True),
        ("association", "correct_reentry_rate", True),
        ("association", "false_reentry_rate", False),
        ("association", "precision", True),
        ("confidence", "assoc_nll_nats", False),
    ):
        diffs = []
        a_win, b_win = 0, 0
        for seq in top15_seqs:
            va = top15_per_seq["R5_visual_appearance_no_team"][seq][sec][metric]
            vb = top15_per_seq["R5_global_bipartite_geom"][seq][sec][metric]
            d = va - vb
            diffs.append(d)
            if (d > 1e-9) if hi else (d < -1e-9):
                a_win += 1
            elif (d < -1e-9) if hi else (d > 1e-9):
                b_win += 1
        paired_app_vs_geom[metric] = {
            "mean_diff": round(float(np.mean(diffs)), 4),
            "std_diff": round(float(np.std(diffs, ddof=0)), 4),
            "n_app_better": a_win,
            "n_geom_better": b_win,
        }

    payload = {
        "experiment_id": "goalx_week6_level_b_soccernet_gsr_v1",
        "evidence_level": "level_b_real_broadcast",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dataset": "soccernet_gsr_2024_valid",
        "n_total_sequences": len(seqs),
        "n_sequences_with_reentries": sum(1 for _, c in seq_reentry_counts if c > 0),
        "top15_sequences": top15_seqs,
        "level_b_vs_level_c_disclaimer": (
            "Level B uses REAL 1080p broadcast RGB frames, REAL camera exits/occlusions, and causal "
            "torso+shorts visual color descriptors, but consumes SoccerNet GSR ground-truth bbox_image "
            "and bbox_pitch annotations rather than a live detector + live homography estimator. "
            "Off-screen ground truth is unavailable in SoccerNet GSR. This is NOT Level C deployment."
        ),
        "all_58_sequences_geometry_only": all58_summary,
        "top15_sequences_real_appearance_comparison": top15_summary,
        "top15_paired_visual_app_vs_geom": paired_app_vs_geom,
        "top15_per_sequence": top15_per_seq,
    }
    out_file = out_dir / "week6_level_b_soccernet_results.json"
    write_json(out_file, payload)
    print(f"[W6-B] Completed in {payload['elapsed_s']:.1f}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
