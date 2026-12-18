"""Build the GoalX Week 5 Visual Showcase: Camera-Aware Negative Evidence & Visibility-Consistent Filtering.

Follows `docs/EXPERIMENT_OUTPUT_STANDARD.md` and reuses `research/real_data/visualisation/pitch_theme.py`.
Generates under `reports/visualizations/week5/`:
  - 6 publication-grade scientific figures (PNG 200 DPI + vector SVG) under `images/`
  - 1 data-driven 1280x720 H.264 MP4 + 640x360 GIF pitch animation under `videos/`
  - Self-contained offline `index.html`, complete `manifest.json`, `README.md`
  - Shareable ZIP archive `reports/visualizations/GoalX_Week5_Negative_Evidence.zip`
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.context import B5Config, B5_TEAM_METHOD_ID, run_b5_context_aware
from baselines.kinematic import B2Config
from baselines.negative_evidence import (
    NegativeEvidenceConfig,
    negative_observation_likelihood,
    update_single_gaussian_with_negative_evidence,
)
from evaluation.data_loader import load_period_tracking
from evaluation.week2_benchmark import PreparedMatch
from evaluation.week4_benchmark import ContextPreparedMatch
from visibility.camera import points_in_polygon
from visibility.camera_uncertainty import (
    CAMERA_NOISE_PRESETS,
    camera_inclusion_probability,
    simulate_estimated_camera_observations,
)
from visibility.visibility_sim import (
    DetectorDropoutConfig,
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
    VIS_VISIBLE_DETECTED,
)
from visualisation.pitch_theme import (
    PALETTE,
    apply_scientific_style,
    draw_football_pitch,
    draw_gaussian_hdr,
    render_offline_gallery_html,
    save_figure_pair,
)


def _git_head_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _load_j03wmx_p2_week5_replay(norm_root: Path, w2: dict, w4: dict, w5: dict) -> dict[str, Any]:
    w2_cfg = w2["config"]
    w4_cfg = w4["config"]
    w5_cfg = w5["config"]
    cache_dir = norm_root / "cache_5hz"
    inf_fps = float(w2_cfg["inference_fps"])
    policy_id = str(w2_cfg["primary_camera_policy"])
    seed = int(w2_cfg["seed"])
    drop_cfg = DetectorDropoutConfig(**w2_cfg["detector_dropout"])
    ball_drop_cfg = DetectorDropoutConfig(
        miss_rate=float(w4_cfg["ball_dropout"]["miss_rate"]),
        mean_burst_steps=float(w4_cfg["ball_dropout"]["mean_burst_steps"]),
        seed=seed + int(w4_cfg["ball_dropout"]["seed_offset"]),
    )

    p2 = load_period_tracking(norm_root / "dfl_idsse/DFL-MAT-J03WMX/tracking_p2.csv.gz", inference_fps=inf_fps, cache_dir=cache_dir)
    cm = ContextPreparedMatch(PreparedMatch("dfl_idsse", "DFL-MAT-J03WMX", [p2], policy_id, drop_cfg, seed), ball_drop_cfg)
    true_cams = cm.base.camera_states_by_period[2]
    noise_prim = CAMERA_NOISE_PRESETS[str(w5_cfg["primary_camera_noise_preset"])]
    mid_hash = sum(ord(c) for c in "DFL-MAT-J03WMX")
    est_cams = simulate_estimated_camera_observations(true_cams, noise_prim, seed=int(w5_cfg["camera_noise_seed_offset"]) + mid_hash + 2 * 97)

    locked_b2 = B2Config(**w2["metrica_zero_shot_consensus_params"]["B2_windowed_damped_cv"])
    cons_team = w4["metrica_zero_shot_consensus_params"][B5_TEAM_METHOD_ID]
    b5_cfg = B5Config(
        b2=locked_b2, use_team_context=True, use_ball_context=False,
        lambda_team=float(cons_team["lambda_team"]), pair_var_floor_m2=float(cons_team["pair_var_floor_m2"]),
        method_id="B5_all_history",
    )
    cats = cm.base.categories_by_period[2]
    obs_xy = cm.base.obs_xy_by_period[2]
    ball_obs = cm.ball_obs_xy_by_period[2]
    recs_b5 = run_b5_context_aware(
        match_id="DFL-MAT-J03WMX", period=2, frame_ids=p2.frame_ids, timestamps_s=p2.timestamps_s,
        entity_ids=p2.entity_ids, team_ids=p2.team_ids, obs_xy=obs_xy, visibility_categories=cats,
        ball_obs_xy=ball_obs, cfg=b5_cfg,
    )
    b5_by_key = {(r.frame_id, r.entity_id): r for r in recs_b5}
    pdet_prim = float(w5["metrica_zero_shot_consensus_pdet"]["B5_neg_ev"])
    return {
        "pdata": p2,
        "true_cams": true_cams,
        "est_cams": est_cams,
        "cats": cats,
        "obs_xy": obs_xy,
        "ball_obs": ball_obs,
        "b5_by_key": b5_by_key,
        "pdet_prim": pdet_prim,
        "policy_id": policy_id,
    }


def _fig01_method_comparison(w5: dict, img_dir: Path) -> dict[str, Any]:
    apply_scientific_style()
    dfl = w5["dfl_lomo_summary"]
    met = w5["metrica_zero_shot_summary"]
    off = VIS_CAMERA_EXCLUDED
    inf = VIS_IN_FOV_DETECTOR_MISS

    methods = [
        ("B2\n(W2)", "B2", PALETTE["b2"]),
        ("B2+NegEv\n(W5)", "B2_neg_ev", "#f59e0b"),
        ("B5 All-H\n(W4)", "B5_all_history", PALETTE["b5"]),
        ("B5 EMA60\n(W4.1)", "B5_ema_60s", "#14b8a6"),
        ("B5+NegEv\n(W5 Prim)", "B5_neg_ev", "#047857"),
        ("B5 EMA60\n+NegEv*", "B5_ema60_neg_ev", "#0f766e"),
        ("ExactCam\nOracle†", "B5_neg_ev_exact_cam_oracle_diag", PALETTE["b4"]),
        ("HardMask\nDiag‡", "B5_hard_fov_mask_diag", "#dc2626"),
        ("ShufCam\nCtrl", "NC_shuffled_camera_neg_ev", PALETTE["nc_shuf"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.2))
    xm = np.arange(len(methods))
    w_b = 0.38

    specs = [
        (axes[0, 0], "Off-Screen MDE (m) ↓", off, "mde_m", 1.0, "{:.2f}"),
        (axes[0, 1], "Off-Screen Energy Score (m) ↓", off, "energy_score_m", 1.0, "{:.2f}"),
        (axes[0, 2], "Off-Screen Exact NLL (nats) ↓", off, "nll_exact_nats", 1.0, "{:.2f}"),
        (axes[1, 0], "Off-Screen Point FOV Violation (%) ↓", off, "point_fov_violation_rate", 100.0, "{:.1f}%"),
        (axes[1, 1], "Off-Screen Pred. Mass in True V_t (%) ↓", off, "mean_mass_in_true_fov", 100.0, "{:.1f}%"),
        (axes[1, 2], "In-FOV Detector Miss NLL (nats) ↓ [Safety]", inf, "nll_exact_nats", 1.0, "{:.2f}"),
    ]

    for ax, title, cat_k, m_k, scale, fmt in specs:
        d_vals = [scale * dfl[k][cat_k][m_k]["mean"] for _, k, _ in methods]
        m_vals = [scale * met[k][cat_k][m_k]["mean"] for _, k, _ in methods]
        cols = [c for _, _, c in methods]
        b1 = ax.bar(xm - w_b / 2, d_vals, width=w_b * 0.92, color=cols, alpha=0.92, label="DFL LOMO (N=7)")
        b2 = ax.bar(xm + w_b / 2, m_vals, width=w_b * 0.92, color=cols, alpha=0.45, hatch="//", edgecolor="#1e293b", lw=0.6, label="Metrica ZS (N=3)")
        ymax = max(max(d_vals), max(m_vals))
        for b in b1:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02 * ymax, fmt.format(b.get_height()), ha="center", va="bottom", fontsize=6.8, fontweight="bold", rotation=0)
        ax.set_xticks(xm)
        ax.set_xticklabels([lbl for lbl, _, _ in methods], fontsize=7.6)
        ax.set_title(title, pad=7)
        ax.set_ylim(0 if "NLL" not in title else max(0, min(min(d_vals), min(m_vals)) * 0.72), ymax * 1.18)

    axes[0, 0].legend(loc="upper right", fontsize=8.3)
    fig.suptitle(
        "Week 5 Main Benchmark: Uncertain-Camera Negative Evidence vs. Baselines, Oracle Camera, Hard Mask & Shuffled-Camera Control",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.01,
        "Solid bars = DFL 7-match LOMO (labels shown); hatched bars = Metrica 3-match zero-shot (0 Metrica tuning). *Separate experimental variant. †Exact-camera oracle diagnostic. ‡Hard FOV mask breaks NLL and in-FOV detector misses.",
        ha="center", fontsize=8.3, color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.95])
    paths = save_figure_pair(fig, img_dir, "01_method_comparison_offscreen_and_infov")
    return {
        "id": "w5_fig01_method_comparison",
        "title": "Week 5 Method Comparison: Off-Screen Accuracy, Camera Consistency & In-FOV Miss Safety",
        **paths,
        "source_files": ["week5_benchmark_results.json"],
        "dataset": "DFL/IDSSE (7 matches) & Metrica Sports (3 matches), separated",
        "method": "B2, B5_all_history, B5_ema_60s, B2_neg_ev, B5_neg_ev, B5_ema60_neg_ev, exact_cam_oracle_diag, hard_fov_mask_diag, NC_shuffled_camera",
        "camera_policy": "medium_broadcast (realistic_primary uncertain camera)",
        "split": "DFL 7-match LOMO + Metrica 3-match zero-shot",
        "shows_ground_truth": False,
        "synthetic_camera_or_dropout": True,
        "caption": "Soft probabilistic negative evidence with uncertain camera geometry cuts point FOV violations by ~70–77% and improves MDE, Energy Score, and exact NLL on both DFL and Metrica while preserving in-FOV detector-miss safety — unlike hard FOV masking, which explodes NLL on both categories.",
    }


def _fig02_per_match_improvement(w5: dict, img_dir: Path) -> dict[str, Any]:
    apply_scientific_style()
    d_pair = w5["dfl_lomo_paired_comparisons"]["B5_neg_ev_vs_B5_all_history_offscreen"]
    m_pair = w5["metrica_zero_shot_paired_comparisons"]["B5_neg_ev_vs_B5_all_history_offscreen"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.0), sharey=True)
    panels = [
        ("mde_m", "Off-Screen MDE (m) ↓", 1.0, "{:+.2f} m"),
        ("energy_score_m", "Off-Screen Energy Score (m) ↓", 1.0, "{:+.2f} m"),
        ("point_fov_violation_rate", "Point FOV Violation Rate (%) ↓", 100.0, "{:+.1f} pp"),
    ]
    labels = [r["match_id"].replace("DFL-MAT-", "DFL ") for r in d_pair["mde_m"]["per_match"]] + [
        r["match_id"].replace("Sample_", "Metrica ") for r in m_pair["mde_m"]["per_match"]
    ]
    y = np.arange(len(labels))[::-1]

    for ax, (mkey, title, scale, fmt) in zip(axes, panels):
        rows = [(r["b"] * scale, r["a"] * scale, (r["a"] - r["b"]) * scale, "DFL") for r in d_pair[mkey]["per_match"]] + [
            (r["b"] * scale, r["a"] * scale, (r["a"] - r["b"]) * scale, "Metrica") for r in m_pair[mkey]["per_match"]
        ]
        for idx, (vb, va, diff, ds) in enumerate(rows):
            yi = y[idx]
            col = "#047857" if ds == "DFL" else "#2563eb"
            ax.plot([vb, va], [yi, yi], color=col, lw=2.4, alpha=0.85, zorder=2)
            ax.scatter([vb], [yi], color=PALETTE["b5"], s=65, zorder=4, edgecolors="white", lw=0.7, label="B5 All-History (W4)" if idx == 0 else None)
            ax.scatter([va], [yi], color=col, marker="D", s=75, zorder=5, edgecolors="white", lw=0.7, label=f"B5 + NegEv ({ds})" if idx in (0, 7) else None)
            ax.text(min(va, vb) - (0.04 if scale == 1.0 else 0.35), yi, fmt.format(diff), ha="right", va="center", fontsize=8.0, fontweight="bold", color=col)
        ax.axhline(2.5, color="#64748b", ls="--", lw=1.0)
        ax.set_title(title)
        ax.set_xlabel(title)
        ax.margins(x=0.22)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontweight="bold")
    handles, lg = axes[0].get_legend_handles_labels()
    fig.legend(handles, lg, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=9.0)
    fig.suptitle(
        "Per-Match Impact of Probabilistic Negative Evidence: B5 All-History (W4) → B5 + NegEv (W5, Uncertain Camera)",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.01,
        "Descriptive paired differences across 7 DFL LOMO + 3 Metrica zero-shot matches (camera_excluded_offscreen, <= 10 s). No population-level significance claimed from N = 10 matches.",
        ha="center", fontsize=8.3, color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.89])
    paths = save_figure_pair(fig, img_dir, "02_per_match_improvement_and_fov")
    return {
        "id": "w5_fig02_per_match",
        "title": "Per-Match Paired Improvement & Camera-Consistency Gain (10/10 Matches)",
        **paths,
        "source_files": ["week5_benchmark_results.json"],
        "dataset": "DFL/IDSSE (7 matches) & Metrica Sports (3 matches)",
        "method": "B5_all_history vs B5_neg_ev (realistic_primary uncertain camera)",
        "camera_policy": "medium_broadcast",
        "split": "DFL 7-match LOMO + Metrica 3-match zero-shot",
        "shows_ground_truth": False,
        "synthetic_camera_or_dropout": True,
        "caption": "Paired dumbbell comparisons across all 10 held-out matches showing how adding uncertain-camera probabilistic negative evidence to B5 simultaneously reduces MDE, Energy Score, and point FOV violations.",
    }


def _fig03_posterior_update_mechanism(replay: dict[str, Any], img_dir: Path) -> dict[str, Any]:
    """3-panel 2D density visualization showing how L_t(x) reshapes a real B5 prior on the pitch."""
    apply_scientific_style()
    p2 = replay["pdata"]
    true_cams = replay["true_cams"]
    est_cams = replay["est_cams"]
    cats = replay["cats"]
    b5_k = replay["b5_by_key"]
    pdet = replay["pdet_prim"]

    # Find a vivid real off-screen frame in J03WMX P2 where B5 prior mean sits INSIDE true V_t (FOV violation!)
    best = None
    for t in range(100, len(p2.frame_ids), 2):
        poly_t = true_cams[t].unclipped_polygon_pitch
        fid = int(p2.frame_ids[t])
        for i, eid in enumerate(p2.entity_ids):
            if cats[t, i] != VIS_CAMERA_EXCLUDED or not p2.gt_available[t, i]:
                continue
            r = b5_k.get((fid, eid))
            if r is None or r.abstained or r.evidence_age_s is None or not (4.0 <= r.evidence_age_s <= 9.5):
                continue
            if not bool(points_in_polygon(r.mean_xy, poly_t)):
                continue
            gt = p2.positions_xy[t, i]
            upd = update_single_gaussian_with_negative_evidence(
                r.mean_xy, r.cov_xy, est_cams[t], NegativeEvidenceConfig(p_det=pdet, strength=1.0), y_eval=gt
            )
            gain = float(np.linalg.norm(r.mean_xy - gt) - np.linalg.norm(upd["mean_xy"] - gt))
            if gain > 2.0 and not bool(points_in_polygon(upd["mean_xy"], poly_t)):
                score = gain
                if best is None or score > best[0]:
                    best = (score, t, i, r, upd, gt)
        if best is not None and best[0] > 4.5:
            break

    assert best is not None, "Could not locate vivid FOV-violation correction example in J03WMX P2"
    _, t_sel, ent_i, r_prior, upd, gt_pt = best
    cs_true = true_cams[t_sel]
    cs_est = est_cams[t_sel]
    eid_short = p2.entity_ids[ent_i].split(":")[-1]

    # Build dense 2D pitch grid for smooth contour heatmaps
    xs = np.linspace(0.0, p2.pitch_length_m, 160)
    ys = np.linspace(0.0, p2.pitch_width_m, 110)
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack([gx.ravel(), gy.ravel()])

    # 1. Prior density p_t^-(x)
    diff = grid - r_prior.mean_xy[None, :]
    inv_c = np.linalg.inv(r_prior.cov_xy)
    det_c = float(np.linalg.det(r_prior.cov_xy))
    maha = np.einsum("ni,ij,nj->n", diff, inv_c, diff)
    p_prior = (np.exp(-0.5 * maha) / (2.0 * np.pi * np.sqrt(det_c))).reshape(gx.shape)

    # 2. Likelihood L_t(x) = 1 - q_t(x) * p_det
    q_grid = camera_inclusion_probability(grid, cs_est)
    like_grid = negative_observation_likelihood(q_grid, NegativeEvidenceConfig(p_det=pdet, strength=1.0)).reshape(gx.shape)

    # 3. Posterior density p_t^+(x | D_t=0) = L_t(x) * p_t^-(x) / Z_t
    p_post = (like_grid * p_prior) / max(upd["Z_t"], 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8))
    vmax = max(float(np.max(p_prior)), float(np.max(p_post)))

    # Panel 1: Prior p_t^-(x)
    ax = axes[0]
    draw_football_pitch(ax, p2.pitch_length_m, p2.pitch_width_m, dark_mode=True)
    ax.contourf(gx, gy, p_prior, levels=np.linspace(vmax * 0.04, vmax, 14), cmap="YlOrRd", alpha=0.68, zorder=2)
    ax.add_patch(patches.Polygon(cs_true.visible_polygon_pitch, closed=True, fill=False, edgecolor="#facc15", lw=2.0, ls="-", zorder=4, label="True camera FOV V_t (eval)"))
    ax.add_patch(patches.Polygon(cs_est.est_unclipped_polygon_pitch, closed=True, fill=False, edgecolor="#38bdf8", lw=1.6, ls="--", zorder=4.2, label="Estimated camera FOV (noisy)"))
    ax.scatter([r_prior.mean_xy[0]], [r_prior.mean_xy[1]], c=PALETTE["b2"], s=95, edgecolors="white", zorder=7, label=f"B5 Prior Mean (err={np.linalg.norm(r_prior.mean_xy - gt_pt):.1f} m)")
    ax.scatter([gt_pt[0]], [gt_pt[1]], c="#facc15", marker="*", s=220, edgecolors="black", zorder=8, label="Eval-Only GT (hidden)")
    ax.set_title(f"1. Prior p_t⁻(x) — B5 All-History\n(Mass in Est FOV = {100*upd['prior_mass_in_est_fov']:.1f}%, Mean INSIDE V_t!)", fontsize=10.2)
    ax.legend(loc="lower left", fontsize=7.5, facecolor="#0f172a", labelcolor="white", edgecolor="#475569")

    # Panel 2: Soft Negative-Observation Likelihood L_t(x)
    ax = axes[1]
    draw_football_pitch(ax, p2.pitch_length_m, p2.pitch_width_m, dark_mode=True)
    im = ax.contourf(gx, gy, like_grid, levels=np.linspace(0.1, 1.0, 19), cmap="coolwarm_r", alpha=0.72, zorder=2)
    ax.add_patch(patches.Polygon(cs_est.est_unclipped_polygon_pitch, closed=True, fill=False, edgecolor="#38bdf8", lw=1.8, ls="--", zorder=4))
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Likelihood L_t(x) = 1 − q_t(x)·p_det", fontsize=8.3)
    ax.set_title(f"2. Probabilistic Likelihood P(D_t=0 | x)\n(p_det={pdet:.2f}, σ_uv={cs_est.boundary_sigma_u:.2f} — Strictly > 0 Everywhere)", fontsize=10.2)

    # Panel 3: Posterior p_t^+(x | D_t=0)
    ax = axes[2]
    draw_football_pitch(ax, p2.pitch_length_m, p2.pitch_width_m, dark_mode=True)
    ax.contourf(gx, gy, p_post, levels=np.linspace(vmax * 0.04, vmax, 14), cmap="YlGn", alpha=0.72, zorder=2)
    ax.add_patch(patches.Polygon(cs_true.visible_polygon_pitch, closed=True, fill=False, edgecolor="#facc15", lw=2.0, ls="-", zorder=4))
    ax.add_patch(patches.Polygon(cs_est.est_unclipped_polygon_pitch, closed=True, fill=False, edgecolor="#38bdf8", lw=1.6, ls="--", zorder=4.2))
    ax.scatter([r_prior.mean_xy[0]], [r_prior.mean_xy[1]], c=PALETTE["b2"], s=65, alpha=0.7, edgecolors="white", zorder=6.5, label="Prior mean")
    ax.scatter([upd["mean_xy"][0]], [upd["mean_xy"][1]], c=PALETTE["b5"], marker="s", s=100, edgecolors="white", zorder=7.5, label=f"Posterior Mean (err={np.linalg.norm(upd['mean_xy'] - gt_pt):.1f} m)")
    ax.annotate("", xy=upd["mean_xy"], xytext=r_prior.mean_xy, arrowprops={"arrowstyle": "->", "color": "white", "lw": 2.0}, zorder=7.2)
    ax.scatter([gt_pt[0]], [gt_pt[1]], c="#facc15", marker="*", s=220, edgecolors="black", zorder=8, label="Eval-Only GT (hidden)")
    ax.set_title(f"3. Non-Gaussian Posterior p_t⁺(x | D_t=0)\n(Mass in Est FOV = {100*upd['post_mass_in_est_fov']:.1f}%, Mean Outside V_t)", fontsize=10.2)
    ax.legend(loc="lower left", fontsize=7.5, facecolor="#0f172a", labelcolor="white", edgecolor="#475569")

    fig.suptitle(
        f"How Probabilistic Negative Evidence Reshapes a Predictive Distribution (DFL-MAT-J03WMX P2, {eid_short}, t={p2.timestamps_s[t_sel]:.1f} s, age={r_prior.evidence_age_s:.1f} s)",
        fontsize=12.6, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.01,
        "Tracking-based simulated-camera example. Blue dashed = noisy estimated frustum available to filter; yellow solid = true frustum (eval only); gold star = hidden evaluation-only GT. Notice positive residual density retained inside V_t (never hard-clipped).",
        ha="center", fontsize=8.3, color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    paths = save_figure_pair(fig, img_dir, "03_negative_evidence_posterior_update")
    return {
        "id": "w5_fig03_posterior_update",
        "title": "How Probabilistic Negative Evidence Reshapes the 2D Predictive Distribution",
        **paths,
        "source_files": ["week5_benchmark_results.json", "cache_5hz/DFL-MAT-J03WMX P2"],
        "dataset": f"DFL-MAT-J03WMX Period 2 ({eid_short}, t={p2.timestamps_s[t_sel]:.1f} s)",
        "method": f"B5_all_history prior -> B5_neg_ev (p_det={pdet}, realistic_primary camera)",
        "camera_policy": replay["policy_id"],
        "split": "DFL-MAT-J03WMX diagnostic snapshot",
        "shows_ground_truth": True,
        "synthetic_camera_or_dropout": True,
        "caption": "Visual anatomy of the Week 5 update on a real off-screen FOV violation: multiplying the Gaussian prior by the smooth uncertain-camera non-detection likelihood carves probability mass out of the estimated frustum while retaining positive support inside V_t.",
    }


def _fig04_horizon_and_calibration(w5: dict, img_dir: Path) -> dict[str, Any]:
    apply_scientific_style()
    dfl = w5["dfl_lomo_summary"]
    off = VIS_CAMERA_EXCLUDED
    horizons = ["0.4", "1.0", "2.0", "3.0", "5.0", "8.0"]
    hx = np.array([float(h) for h in horizons])
    lvls = ["50", "80", "90", "95"]
    nom = np.array([50.0, 80.0, 90.0, 95.0])

    series = [
        ("B2 Kinematic", "B2", PALETTE["b2"], "o", "--"),
        ("B5 All-History (W4)", "B5_all_history", PALETTE["b5"], "s", "-"),
        ("B5 + NegEv (W5 Prim)", "B5_neg_ev", "#047857", "D", "-"),
        ("B5 Hard Mask (Diag)", "B5_hard_fov_mask_diag", "#dc2626", "^", ":"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.8))

    # 1. MDE vs Horizon
    ax = axes[0, 0]
    for lbl, k, col, mk, ls in series:
        ys = [dfl[k][off]["by_horizon"][h]["mde_m"]["mean"] for h in horizons]
        ax.plot(hx, ys, color=col, marker=mk, ls=ls, lw=2.2, label=lbl)
    ax.set_xticks(hx)
    ax.set_xticklabels([f"{h} s" for h in horizons])
    ax.set_ylabel("DFL LOMO MDE (m) ↓")
    ax.set_title("Off-Screen MDE Across Horizons (0.4–8.0 s)")
    ax.legend(loc="upper left", fontsize=8.2)

    # 2. Point FOV Violation vs Horizon
    ax = axes[0, 1]
    for lbl, k, col, mk, ls in series:
        ys = [100.0 * dfl[k][off]["by_horizon"][h]["point_fov_violation_rate"]["mean"] for h in horizons]
        ax.plot(hx, ys, color=col, marker=mk, ls=ls, lw=2.2, label=lbl)
    ax.set_xticks(hx)
    ax.set_xticklabels([f"{h} s" for h in horizons])
    ax.set_ylabel("Point FOV Violation Rate (%) ↓")
    ax.set_title("Point FOV Violations Across Horizons (5–8 s Peak Cut)")
    ax.legend(loc="upper left", fontsize=8.2)

    # 3. 50/80/90/95% HDR Calibration Curve
    ax = axes[1, 0]
    ax.plot([45, 100], [45, 100], "k--", lw=1.2, label="Ideal calibration")
    for lbl, k, col, mk, ls in series:
        emp = [100.0 * dfl[k][off]["hdr_coverage"][l]["mean"] for l in lvls]
        a90 = dfl[k][off]["hdr_area_m2"]["90"]["mean"]
        ax.plot(nom, emp, color=col, marker=mk, ls=ls, lw=2.2, label=f"{lbl} (A90={a90:.0f} m²)")
    ax.set_xlabel("Nominal HDR Level (%)")
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("Non-Gaussian HDR Calibration vs. Sharpness (DFL LOMO)")
    ax.set_xlim(46, 99)
    ax.set_ylim(58, 101)
    ax.legend(loc="lower right", fontsize=8.0)

    # 4. Age-Band 90% HDR Coverage & Sharpness
    ax = axes[1, 1]
    bands = ["(0,1]s", "(1,3]s", "(3,5]s", "(5,10]s"]
    xb = np.arange(len(bands))
    ax.axhline(90.0, color="#0f172a", ls="--", lw=1.0)
    for lbl, k, col, mk, ls in series:
        covs = [100.0 * dfl[k][off]["by_age_band"][ab]["hdr_coverage"]["90"] for ab in bands]
        ax.plot(xb, covs, color=col, marker=mk, ls=ls, lw=2.2, label=lbl)
    ax.set_xticks(xb)
    ax.set_xticklabels(bands)
    ax.set_xlabel("Evidence Age Band")
    ax.set_ylabel("Empirical 90% HDR Coverage (%)")
    ax.set_title("Age-Stratified 90% HDR Calibration (Hard Mask Under-Covers at 5–10 s)")
    ax.set_ylim(78, 101)
    ax.legend(loc="lower left", fontsize=8.1)

    fig.suptitle(
        "Week 5 Horizon Behavior & Non-Gaussian HDR Calibration (DFL 7-Match LOMO, <= 10 s)",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.95])
    paths = save_figure_pair(fig, img_dir, "04_horizon_and_calibration_week5")
    return {
        "id": "w5_fig04_horizon_calibration",
        "title": "Horizon Error, FOV Violations & Non-Gaussian HDR Calibration (DFL LOMO)",
        **paths,
        "source_files": ["week5_benchmark_results.json"],
        "dataset": "DFL/IDSSE (7-match LOMO)",
        "method": "B2, B5_all_history, B5_neg_ev, B5_hard_fov_mask_diag",
        "camera_policy": "medium_broadcast",
        "split": "DFL 7-match LOMO",
        "shows_ground_truth": False,
        "synthetic_camera_or_dropout": True,
        "caption": "B5_neg_ev maintains calibrated 90% HDR coverage across all age bands (including 5–10 s) while slashing 8.0 s FOV violations sharply; hard FOV masking collapses 5–10 s HDR coverage below nominal.",
    }


def _fig05_ablations_robustness(w5: dict, img_dir: Path) -> dict[str, Any]:
    apply_scientific_style()
    off = VIS_CAMERA_EXCLUDED
    inf = VIS_IN_FOV_DETECTOR_MISS
    abl_a = w5["ablation_a_pdet_sensitivity_j03wmx"]
    abl_b = w5["ablation_b_camera_uncertainty_j03wmx"]
    abl_c = w5["ablation_c_dropout_stress_j03wmx"]
    abl_d = w5["ablation_d_camera_policies_j03wmx"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.0))

    # A. Detection Reliability Sensitivity (p_det)
    ax = axes[0, 0]
    pds = [0.0, 0.50, 0.70, 0.85, 0.92, 0.97]
    ks_a = [f"p_det={p}" for p in pds]
    ax.plot(pds, [abl_a[k][off]["nll_exact_nats"] for k in ks_a], color="#047857", marker="s", lw=2.3, label="Off-Screen Exact NLL (left)")
    ax.set_xlabel("Parameterized Conditional Detection Probability p_det")
    ax.set_ylabel("Off-Screen Exact NLL (nats) ↓", color="#047857")
    ax.tick_params(axis="y", colors="#047857")
    ax2 = ax.twinx()
    ax2.plot(pds, [abl_a[k][inf]["nll_exact_nats"] for k in ks_a], color="#dc2626", marker="D", ls="--", lw=2.2, label="In-FOV Miss NLL (right)")
    ax2.set_ylabel("In-FOV Detector Miss NLL (nats) ↓", color="#dc2626")
    ax2.tick_params(axis="y", colors="#dc2626")
    ax.set_title("Ablation A: p_det Sensitivity (Off-Screen Gain vs. In-FOV Cost)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", fontsize=8.0)

    # B. Camera Geometry Uncertainty
    ax = axes[0, 1]
    presets = ["exact_oracle", "mild", "realistic_primary", "severe", "severe_mismatched_overconfident"]
    p_lbls = ["Exact*\n(Oracle)", "Mild\n0.75m/0.75°", "Realistic\n1.5m/1.5°", "Severe\n3.0m/3.0°", "Severe+\nOverconf σ"]
    xp = np.arange(len(presets))
    es_b = [abl_b[k][off]["energy_score_m"] for k in presets]
    nll_b = [abl_b[k][off]["nll_exact_nats"] for k in presets]
    b1 = ax.bar(xp - 0.18, es_b, width=0.36, color="#047857", alpha=0.88, label="Off-Screen Energy Score (m)")
    ax2 = ax.twinx()
    b2 = ax2.bar(xp + 0.18, nll_b, width=0.36, color="#2563eb", alpha=0.75, label="Off-Screen Exact NLL (nats)")
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", fontsize=7.6, fontweight="bold", color="#1e40af")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=8.0)
    ax.set_ylabel("Energy Score (m) ↓", color="#047857")
    ax2.set_ylabel("Exact NLL (nats) ↓", color="#1e40af")
    ax.set_ylim(2.5, 3.15)
    ax2.set_ylim(4.4, 5.25)
    ax.set_title("Ablation B: Camera Geometry Noise & Boundary Mismatch")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)

    # C. Detector Dropout Stress Test (0% -> 25%) on In-FOV Miss & All-D0 NLL
    ax = axes[1, 0]
    mrs = [0.0, 0.05, 0.15, 0.25]
    mr_pct = [100 * m for m in mrs]
    ks_c = [f"miss_rate={m}" for m in mrs]
    ax.plot(mr_pct, [abl_c[k]["B5_prior"]["all_unobserved_D0"]["nll_exact_nats"] for k in ks_c], color=PALETTE["b5"], marker="s", lw=2.2, label="B5 Prior (All D=0 NLL)")
    ax.plot(mr_pct, [abl_c[k]["B5_neg_ev"]["all_unobserved_D0"]["nll_exact_nats"] for k in ks_c], color="#047857", marker="D", lw=2.3, label="B5 + NegEv (All D=0 NLL)")
    ax.plot(mr_pct, [abl_c[k]["B5_hard_mask_diag"]["all_unobserved_D0"]["nll_exact_nats"] for k in ks_c], color="#dc2626", marker="^", ls=":", lw=2.2, label="Hard Mask Diag (All D=0 NLL)")
    ax.set_xticks(mr_pct)
    ax.set_xticklabels([f"{int(p)}%" for p in mr_pct])
    ax.set_xlabel("Actual Synthetic Detector Dropout Rate (%) [Fixed Assumed p_det]")
    ax.set_ylabel("All-Unobserved (D=0) Exact NLL (nats) ↓")
    ax.set_title("Ablation C: Detector Dropout Stress Test (Overconfidence Check)")
    ax.legend(loc="upper left", fontsize=8.0)

    # D. 4 Camera Policies Robustness
    ax = axes[1, 1]
    pids = ["tight_follow", "medium_broadcast", "high_lag_broadcast", "wide_tactical"]
    plbls = ["Tight\nFollow", "Medium\nBroadcast", "High-Lag\nBroadcast", "Wide\nTactical"]
    xd = np.arange(len(pids))
    w_d = 0.26
    ax.bar(xd - w_d, [abl_d[p]["B2"][off]["energy_score_m"] for p in pids], width=w_d, color=PALETTE["b2"], label="B2 ES")
    ax.bar(xd, [abl_d[p]["B5_prior"][off]["energy_score_m"] for p in pids], width=w_d, color=PALETTE["b5"], label="B5 Prior ES")
    ax.bar(xd + w_d, [abl_d[p]["B5_neg_ev"][off]["energy_score_m"] for p in pids], width=w_d, color="#047857", label="B5 + NegEv ES")
    for i, p in enumerate(pids):
        pv_old = 100 * abl_d[p]["B5_prior"][off]["point_fov_violation_rate"]
        pv_new = 100 * abl_d[p]["B5_neg_ev"][off]["point_fov_violation_rate"]
        ax.text(i, abl_d[p]["B2"][off]["energy_score_m"] + 0.12, f"FOV: {pv_old:.1f}→{pv_new:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color="#047857")
    ax.set_xticks(xd)
    ax.set_xticklabels(plbls, fontsize=8.4)
    ax.set_ylabel("Off-Screen Energy Score (m) ↓")
    ax.set_ylim(0, 4.75)
    ax.set_title("Ablation D: 4 Broadcast Camera Policies (4/4 Improve ES & FOV)")
    ax.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "Week 5 Robustness & Sensitivity Ablations on DFL-MAT-J03WMX (A: p_det, B: Camera Noise, C: Dropout, D: 4 Policies)",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.95])
    paths = save_figure_pair(fig, img_dir, "05_ablations_pdet_camera_noise_dropout")
    return {
        "id": "w5_fig05_ablations",
        "title": "Week 5 Ablations: p_det Sensitivity, Camera Geometry Noise, Dropout Stress & 4 Camera Policies",
        **paths,
        "source_files": ["week5_benchmark_results.json"],
        "dataset": "DFL-MAT-J03WMX (Periods 1 & 2)",
        "method": "B5_neg_ev ablations vs B5_prior & B5_hard_mask_diag",
        "camera_policy": "All 4 policies + 5 camera calibration noise presets",
        "split": "DFL-MAT-J03WMX ablation suite",
        "shows_ground_truth": False,
        "synthetic_camera_or_dropout": True,
        "caption": "Four-panel sensitivity audit: probabilistic negative evidence behaves smoothly across p_det, retains gains under severe 3 m / 3° homography noise ONLY when boundary uncertainty is modeled (overconfident sigma hurts NLL), stays robust up to 25% detector dropout, and improves all 4 camera policies.",
    }


def _fig06_failure_cases_week5(replay: dict[str, Any], w5: dict, img_dir: Path) -> dict[str, Any]:
    """3-panel pitch failure diagrams showing where negative evidence hurts or remains limited."""
    apply_scientific_style()
    p2 = replay["pdata"]
    true_cams = replay["true_cams"]
    est_cams = replay["est_cams"]
    b5_k = replay["b5_by_key"]
    pdet = replay["pdet_prim"]
    fdiag = w5["failure_case_diagnostics_j03wmx"]

    # Pick: (1) worst in-FOV detector miss regression in P2, (2) counter-formation 0002F5, (3) GK 0002DR
    in_p2 = [r for r in fdiag["worst_in_fov_miss_regressions"] if r["period"] == 2]
    if in_p2:
        miss_case = in_p2[0]
        t_miss = int(np.argmin(np.abs(p2.timestamps_s - miss_case["timestamp_s"])))
        ent_miss = p2.entity_ids.index(miss_case["entity_id"])
    else:
        # Fallback: locate worst P2 in-FOV miss regression directly
        best_m = (-999.0, 200, 0)
        for t in range(50, len(p2.frame_ids), 4):
            fid = int(p2.frame_ids[t])
            for i, eid in enumerate(p2.entity_ids):
                if replay["cats"][t, i] != VIS_IN_FOV_DETECTOR_MISS or not p2.gt_available[t, i]:
                    continue
                r = b5_k.get((fid, eid))
                if r is None or r.abstained:
                    continue
                gt = p2.positions_xy[t, i]
                u = update_single_gaussian_with_negative_evidence(r.mean_xy, r.cov_xy, est_cams[t], NegativeEvidenceConfig(p_det=pdet), y_eval=gt)
                d = float(np.linalg.norm(u["mean_xy"] - gt) - np.linalg.norm(r.mean_xy - gt))
                if d > best_m[0]:
                    best_m = (d, t, i)
        t_miss, ent_miss = best_m[1], best_m[2]

    t_f5 = int(np.argmin(np.abs(p2.timestamps_s - 2065.2)))
    ent_f5 = next(i for i, e in enumerate(p2.entity_ids) if "0002F5" in e)
    t_gk = int(np.argmin(np.abs(p2.timestamps_s - 2918.8)))
    ent_gk = next(i for i, e in enumerate(p2.entity_ids) if "0002DR" in e)

    panels = [
        (t_miss, ent_miss, "Failure A: Near-Boundary In-FOV Detector Miss\n(Negative Evidence Pushes True In-FOV Player Outward)"),
        (t_f5, ent_f5, "Failure B: Counter-Formation Solo Run (0002F5)\n(Negative Evidence Cannot Foresee Solo Breakaway)"),
        (t_gk, ent_gk, "Failure C: Goalkeeper Late Push (0002DR)\n(GK Already Outside V_t; Rigid Team Drag Persists)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 6.8))
    for ax, (t_idx, ent_i, title) in zip(axes, panels):
        draw_football_pitch(ax, p2.pitch_length_m, p2.pitch_width_m, dark_mode=True)
        eid = p2.entity_ids[ent_i]
        fid = int(p2.frame_ids[t_idx])
        cs_t = true_cams[t_idx]
        cs_e = est_cams[t_idx]
        gt = p2.positions_xy[t_idx, ent_i]
        r_p = b5_k[(fid, eid)]
        u_soft = update_single_gaussian_with_negative_evidence(r_p.mean_xy, r_p.cov_xy, cs_e, NegativeEvidenceConfig(p_det=pdet), y_eval=gt)
        u_hard = update_single_gaussian_with_negative_evidence(r_p.mean_xy, r_p.cov_xy, cs_e, NegativeEvidenceConfig(hard_mask_mode=True), y_eval=gt)

        ax.add_patch(patches.Polygon(cs_t.visible_polygon_pitch, closed=True, facecolor=PALETTE["fov_fill"], edgecolor="#facc15", alpha=0.17, lw=1.8, zorder=1.5, label="True FOV V_t (eval)" if t_idx == t_miss else None))
        ax.add_patch(patches.Polygon(cs_e.est_unclipped_polygon_pitch, closed=True, fill=False, edgecolor="#38bdf8", lw=1.5, ls="--", zorder=2.0, label="Est FOV (noisy)" if t_idx == t_miss else None))
        draw_gaussian_hdr(ax, r_p.mean_xy, r_p.cov_xy, edgecolor=PALETTE["b2"], lw=1.4, ls="--", zorder=4)
        draw_gaussian_hdr(ax, u_soft["mean_xy"], u_soft["cov_xy"], edgecolor=PALETTE["b5"], facecolor=PALETTE["b5"], alpha=0.14, lw=1.8, zorder=4.2)

        ax.scatter([r_p.mean_xy[0]], [r_p.mean_xy[1]], c=PALETTE["b2"], s=85, edgecolors="white", zorder=7, label="B5 Prior Mean" if t_idx == t_miss else None)
        ax.scatter([u_soft["mean_xy"][0]], [u_soft["mean_xy"][1]], c=PALETTE["b5"], marker="s", s=90, edgecolors="white", zorder=7.5, label="B5 + NegEv (Soft)" if t_idx == t_miss else None)
        ax.scatter([u_hard["mean_xy"][0]], [u_hard["mean_xy"][1]], c="#dc2626", marker="X", s=85, edgecolors="white", zorder=7.8, label="Hard Mask Diag" if t_idx == t_miss else None)
        ax.scatter([gt[0]], [gt[1]], c="#facc15", marker="*", s=220, edgecolors="black", zorder=9, label="Eval-Only GT" if t_idx == t_miss else None)

        ep = float(np.linalg.norm(r_p.mean_xy - gt))
        es = float(np.linalg.norm(u_soft["mean_xy"] - gt))
        eh = float(np.linalg.norm(u_hard["mean_xy"] - gt))
        ax.set_title(title, fontsize=10.1, pad=7)
        ax.text(
            0.5, -0.20,
            f"t={p2.timestamps_s[t_idx]:.1f} s ({eid.split(':')[-1]}, age={r_p.evidence_age_s:.1f} s)\nErr: B5={ep:.1f} m | Soft NegEv={es:.1f} m | Hard Mask={eh:.1f} m",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.1, color="white",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#0f172a", "edgecolor": "#475569"},
        )

    handles, lg = axes[0].get_legend_handles_labels()
    fig.legend(handles, lg, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, fontsize=8.3)
    fig.suptitle(
        "Week 5 Candid Failure & Limitation Pitch Diagrams (DFL-MAT-J03WMX Period 2 — Simulated Broadcast Camera)",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.012,
        "Left: near-boundary in-FOV detector miss suffers mild outward push under soft NegEv vs. severe jump under hard mask. Center/Right: solo counter-runs & off-screen GK drag cannot be fixed by negative evidence alone.",
        ha="center", fontsize=8.3, color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.14, 1.0, 0.88])
    paths = save_figure_pair(fig, img_dir, "06_failure_cases_week5_pitch")
    return {
        "id": "w5_fig06_failure_cases",
        "title": "Week 5 Failure & Limitation Cases (In-FOV Boundary Miss, Counter-Run, Goalkeeper Drag)",
        **paths,
        "source_files": ["week5_benchmark_results.json", "cache_5hz/DFL-MAT-J03WMX P2"],
        "dataset": "DFL-MAT-J03WMX Period 2",
        "method": "B5_all_history vs B5_neg_ev (soft) vs B5_hard_fov_mask_diag",
        "camera_policy": replay["policy_id"],
        "split": "DFL-MAT-J03WMX failure audit",
        "shows_ground_truth": True,
        "synthetic_camera_or_dropout": True,
        "caption": "Three failure regimes: a near-boundary in-FOV detector miss (showing why soft p_det < 1 degrades gently while hard masking jumps far outside V_t), an unobservable solo breakaway (0002F5), and stationary goalkeeper drag (0002DR).",
    }


def _render_week5_animation(replay: dict[str, Any], out_vid_dir: Path) -> dict[str, Any]:
    """Render 1280x720 split-screen MP4 + GIF showing B5 prior vs B5+NegEv on a real FOV-violation episode."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH")

    p2 = replay["pdata"]
    true_cams = replay["true_cams"]
    est_cams = replay["est_cams"]
    cats = replay["cats"]
    obs_xy = replay["obs_xy"]
    ball_obs = replay["ball_obs"]
    b5_k = replay["b5_by_key"]
    pdet = replay["pdet_prim"]

    # Locate a rich 15 s Period 2 off-screen episode where B5 prior enters V_t and B5_neg_ev corrects it cleanly!
    best_ep = None
    for i, eid in enumerate(p2.entity_ids):
        k = 80
        while k < len(p2.frame_ids) - 60:
            if cats[k, i] == VIS_CAMERA_EXCLUDED and cats[k - 1, i] == VIS_VISIBLE_DETECTED:
                ek = k
                while ek < len(p2.frame_ids) and cats[ek, i] == VIS_CAMERA_EXCLUDED:
                    ek += 1
                if 25 <= (ek - k) <= 55:
                    n_viol, sum_gain = 0, 0.0
                    for t in range(k, min(ek, k + 50)):
                        if not p2.gt_available[t, i]:
                            continue
                        r = b5_k.get((int(p2.frame_ids[t]), eid))
                        if r is None or r.abstained:
                            continue
                        if bool(points_in_polygon(r.mean_xy, true_cams[t].unclipped_polygon_pitch)):
                            n_viol += 1
                            gt = p2.positions_xy[t, i]
                            u = update_single_gaussian_with_negative_evidence(r.mean_xy, r.cov_xy, est_cams[t], NegativeEvidenceConfig(p_det=pdet), y_eval=gt)
                            sum_gain += float(np.linalg.norm(r.mean_xy - gt) - np.linalg.norm(u["mean_xy"] - gt))
                    if n_viol >= 10 and sum_gain > 20.0:
                        if best_ep is None or sum_gain > best_ep[0]:
                            best_ep = (sum_gain, i, k, min(ek, k + 50))
                k = ek + 1
            else:
                k += 1

    assert best_ep is not None, "No suitable FOV-violation episode found in J03WMX P2"
    _, ent_i, k_off_s, k_off_e = best_ep
    eid = p2.entity_ids[ent_i]
    eid_short = eid.split(":")[-1]
    tid = p2.team_ids[ent_i]
    s_idx = max(0, k_off_s - 15)
    e_idx = min(len(p2.frame_ids), k_off_e + 12)
    idxs = np.arange(s_idx, e_idx, dtype=np.int64)
    ts_seq = p2.timestamps_s[idxs]
    off_t0, off_t1 = float(p2.timestamps_s[k_off_s]), float(p2.timestamps_s[k_off_e - 1])

    # Precompute frame updates & error/FOV traces
    err_prior = np.full(len(idxs), np.nan)
    err_negev = np.full(len(idxs), np.nan)
    mass_prior = np.full(len(idxs), np.nan)
    mass_negev = np.full(len(idxs), np.nan)
    upds: list[dict[str, Any] | None] = []
    for ki, t_idx in enumerate(idxs):
        fid = int(p2.frame_ids[t_idx])
        gt = p2.positions_xy[t_idx, ent_i]
        r = b5_k.get((fid, eid))
        if cats[t_idx, ent_i] != VIS_VISIBLE_DETECTED and r is not None and not r.abstained:
            u = update_single_gaussian_with_negative_evidence(r.mean_xy, r.cov_xy, est_cams[t_idx], NegativeEvidenceConfig(p_det=pdet), y_eval=gt)
            upds.append(u)
            err_prior[ki] = float(np.linalg.norm(r.mean_xy - gt))
            err_negev[ki] = float(np.linalg.norm(u["mean_xy"] - gt))
            mass_prior[ki] = 100.0 * u["prior_mass_in_est_fov"]
            mass_negev[ki] = 100.0 * u["post_mass_in_est_fov"]
        else:
            upds.append(None)

    ymax_err = float(max(10.0, np.nanmax(np.concatenate([err_prior, err_negev, [8.0]])) * 1.18))
    out_vid_dir.mkdir(parents=True, exist_ok=True)
    stem = "01_negative_evidence_pitch_filtering"
    mp4_path = out_vid_dir / f"{stem}.mp4"
    gif_path = out_vid_dir / f"{stem}.gif"
    poster_path = out_vid_dir / f"{stem}_poster.png"
    fps = 5
    width_px, height_px = 1280, 720

    cmd = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{width_px}x{height_px}",
        "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", "-preset", "medium", "-movflags", "+faststart", str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    poster_k = int(np.nanargmax(err_prior - err_negev)) if np.any(np.isfinite(err_prior)) else len(idxs) // 2
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0f172a")
    gt_hist: list[np.ndarray] = []

    try:
        for ki, t_idx in enumerate(idxs):
            fig.clf()
            fig.patch.set_facecolor("#0f172a")
            ts = float(p2.timestamps_s[t_idx])
            fid = int(p2.frame_ids[t_idx])
            cs_t = true_cams[t_idx]
            cs_e = est_cams[t_idx]
            gt_p = p2.positions_xy[t_idx, ent_i]
            cat_i = str(cats[t_idx, ent_i])
            r_p = b5_k.get((fid, eid))
            u_p = upds[ki]
            gt_hist.append(gt_p.copy())

            ax_pitch = fig.add_axes([0.025, 0.085, 0.605, 0.785])
            ax_fov = fig.add_axes([0.675, 0.495, 0.305, 0.365])
            ax_err = fig.add_axes([0.675, 0.115, 0.305, 0.295])

            fig.text(0.025, 0.964, "Week 5 Replay: Camera-Aware Probabilistic Negative-Evidence Filtering", color="#ffffff", fontsize=13.2, fontweight="bold", va="top")
            fig.text(0.025, 0.922, f"DFL-MAT-J03WMX P2 | Target {eid_short} | Uncertain Est. Camera (1.5 m / 1.5° AR1) vs. True FOV", color="#cbd5e1", fontsize=8.6, va="top")
            fig.text(
                0.98, 0.964, "TRACKING-BASED SIMULATED-CAMERA REPLAY (NOT REAL VIDEO)",
                color="#fef08a", fontsize=8.2, fontweight="bold", ha="right", va="top",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#451a03", "edgecolor": "#f59e0b", "lw": 1.1},
            )
            age_s = r_p.evidence_age_s if (r_p is not None and r_p.evidence_age_s is not None) else 0.0
            st_txt = "VISIBLE" if cat_i == VIS_VISIBLE_DETECTED else "CAMERA-EXCLUDED OFF-SCREEN"
            st_col = "#22c55e" if cat_i == VIS_VISIBLE_DETECTED else "#ef4444"
            fig.text(0.98, 0.920, f"t = {ts:6.1f} s  |  Target: {st_txt}  |  Age: {age_s:4.1f} s  |  p_det = {pdet:.2f}", color=st_col, fontsize=8.8, fontweight="bold", ha="right", va="top")

            draw_football_pitch(ax_pitch, p2.pitch_length_m, p2.pitch_width_m, dark_mode=True)
            ax_pitch.add_patch(patches.Polygon(cs_t.visible_polygon_pitch, closed=True, facecolor=PALETTE["fov_fill"], edgecolor="#facc15", alpha=0.16, lw=1.8, zorder=1.5, label="True FOV V_t (eval)"))
            ax_pitch.add_patch(patches.Polygon(cs_e.est_unclipped_polygon_pitch, closed=True, fill=False, edgecolor="#38bdf8", lw=1.7, ls="--", zorder=2.0, label="Noisy Est FOV (filter input)"))

            vis_tm = [obs_xy[t_idx, j] for j in range(len(p2.entity_ids)) if j != ent_i and p2.team_ids[j] == tid and np.all(np.isfinite(obs_xy[t_idx, j]))]
            vis_op = [obs_xy[t_idx, j] for j in range(len(p2.entity_ids)) if p2.team_ids[j] != tid and np.all(np.isfinite(obs_xy[t_idx, j]))]
            if vis_tm:
                a = np.asarray(vis_tm)
                ax_pitch.scatter(a[:, 0], a[:, 1], c=PALETTE["team_target"], s=52, edgecolors="white", lw=0.7, zorder=4.2, label="Visible teammates")
            if vis_op:
                a = np.asarray(vis_op)
                ax_pitch.scatter(a[:, 0], a[:, 1], c=PALETTE["team_opp"], s=40, alpha=0.65, edgecolors="white", lw=0.5, zorder=3.8, label="Visible opponents")
            if np.all(np.isfinite(ball_obs[t_idx])):
                ax_pitch.scatter([ball_obs[t_idx, 0]], [ball_obs[t_idx, 1]], c="#ffffff", edgecolors="#0f172a", s=64, lw=1.2, zorder=9)

            if len(gt_hist) >= 2:
                gh = np.asarray(gt_hist[-30:])
                ax_pitch.plot(gh[:, 0], gh[:, 1], color="#facc15", lw=1.7, ls=":", alpha=0.85, zorder=5)

            if cat_i == VIS_VISIBLE_DETECTED:
                ax_pitch.scatter([gt_p[0]], [gt_p[1]], c="#22c55e", s=135, edgecolors="white", lw=1.8, zorder=9, label="Target (visible)")
            elif r_p is not None and u_p is not None:
                # Plot weighted posterior Gauss-Hermite nodes sized/colored by posterior weight
                nodes = u_p["nodes_xy"]
                ws = u_p["node_weights"]
                ax_pitch.scatter(nodes[:, 0], nodes[:, 1], c=PALETTE["b5"], s=np.clip(ws * 2400.0, 6.0, 90.0), alpha=0.45, zorder=5.2, label="NegEv Weighted Nodes")
                draw_gaussian_hdr(ax_pitch, r_p.mean_xy, r_p.cov_xy, edgecolor=PALETTE["b2"], lw=1.5, ls="--", zorder=6.0)
                draw_gaussian_hdr(ax_pitch, u_p["mean_xy"], u_p["cov_xy"], edgecolor=PALETTE["b5"], lw=1.9, ls="-", zorder=6.3)
                ax_pitch.scatter([r_p.mean_xy[0]], [r_p.mean_xy[1]], c=PALETTE["b2"], s=92, edgecolors="white", lw=1.1, zorder=8.0, label="B5 Prior Mean (W4)")
                ax_pitch.scatter([u_p["mean_xy"][0]], [u_p["mean_xy"][1]], c=PALETTE["b5"], marker="s", s=98, edgecolors="white", lw=1.1, zorder=8.4, label="B5 + NegEv Mean (W5)")
                ax_pitch.scatter([gt_p[0]], [gt_p[1]], c="#facc15", marker="*", s=220, edgecolors="#0f172a", lw=0.9, zorder=9.2, label="Eval-Only GT (hidden)")

            ax_pitch.legend(loc="lower center", bbox_to_anchor=(0.5, -0.105), ncol=4, fontsize=7.4, facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc", framealpha=0.95)

            # Right Top: Predictive Mass Inside Estimated FOV Over Time
            ax_fov.set_facecolor("#1e293b")
            for sp in ax_fov.spines.values():
                sp.set_color("#475569")
            ax_fov.axvspan(off_t0, off_t1, color="#ef4444", alpha=0.14)
            ax_fov.plot(ts_seq[: ki + 1], mass_prior[: ki + 1], color=PALETTE["b2"], lw=2.0, label="B5 Prior Mass in Est FOV")
            ax_fov.plot(ts_seq[: ki + 1], mass_negev[: ki + 1], color=PALETTE["b5"], lw=2.3, label="B5 + NegEv Mass in Est FOV")
            ax_fov.axvline(ts, color="#facc15", lw=1.2, ls=":")
            ax_fov.set_xlim(float(ts_seq[0]), float(ts_seq[-1]))
            ax_fov.set_ylim(0, 100)
            ax_fov.set_ylabel("Mass Inside Est FOV (%)", color="#cbd5e1", fontsize=8.4)
            ax_fov.tick_params(colors="#cbd5e1", labelsize=7.8)
            ax_fov.grid(color="#334155", alpha=0.5, lw=0.6)
            ax_fov.set_title("Camera Consistency: Mass Inside Est. Frustum", color="#f8fafc", fontsize=9.3, fontweight="bold", pad=4)
            ax_fov.legend(loc="upper right", fontsize=7.3, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

            # Right Bottom: Live Displacement Error (Eval-Only GT)
            ax_err.set_facecolor("#1e293b")
            for sp in ax_err.spines.values():
                sp.set_color("#475569")
            ax_err.axvspan(off_t0, off_t1, color="#ef4444", alpha=0.14)
            ax_err.plot(ts_seq[: ki + 1], err_prior[: ki + 1], color=PALETTE["b2"], lw=2.0, label="B5 Prior Err (m)")
            ax_err.plot(ts_seq[: ki + 1], err_negev[: ki + 1], color=PALETTE["b5"], lw=2.3, label="B5 + NegEv Err (m)")
            ax_err.axvline(ts, color="#facc15", lw=1.2, ls=":")
            ax_err.set_xlim(float(ts_seq[0]), float(ts_seq[-1]))
            ax_err.set_ylim(0.0, ymax_err)
            ax_err.set_xlabel("Period 2 Time (s)", color="#cbd5e1", fontsize=8.4)
            ax_err.set_ylabel("Error vs Eval GT (m)", color="#cbd5e1", fontsize=8.4)
            ax_err.tick_params(colors="#cbd5e1", labelsize=7.8)
            ax_err.grid(color="#334155", alpha=0.5, lw=0.6)
            e1 = f"{err_prior[ki]:.1f}m" if np.isfinite(err_prior[ki]) else "vis"
            e2 = f"{err_negev[ki]:.1f}m" if np.isfinite(err_negev[ki]) else "vis"
            ax_err.set_title(f"Live Positional Error (Eval-Only GT) | Prior={e1}  NegEv={e2}", color="#f8fafc", fontsize=9.1, fontweight="bold", pad=4)
            ax_err.legend(loc="upper left", fontsize=7.3, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

            fig.text(0.5, 0.012, "Soft negative evidence down-weights quadrature nodes inside the noisy estimated frustum (blue dashed) without hard-clipping, correcting prior FOV leakage toward hidden GT.", color="#cbd5e1", fontsize=8.3, ha="center", va="bottom")
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            proc.stdin.write(buf.tobytes())
            if ki == poster_k:
                fig.savefig(poster_path, dpi=100, facecolor="#0f172a")
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        plt.close(fig)
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (rc={ret}): {stderr[-300:]}")

    gif_cmd = [
        ffmpeg_bin, "-y", "-i", str(mp4_path),
        "-vf", "fps=5,scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
        str(gif_path),
    ]
    g_res = subprocess.run(gif_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if g_res.returncode != 0:
        raise RuntimeError(f"ffmpeg GIF failed: {g_res.stderr[-300:]}")

    dur_s = round(len(idxs) / float(fps), 2)
    return {
        "id": "w5_anim01_neg_ev_pitch",
        "title": f"Animation: Uncertain-Camera Probabilistic Negative-Evidence Filtering ({eid_short})",
        "mp4": f"videos/{mp4_path.name}",
        "gif": f"videos/{gif_path.name}",
        "poster": f"videos/{poster_path.name}",
        "width": width_px,
        "height": height_px,
        "fps": fps,
        "n_frames": int(len(idxs)),
        "duration_s": dur_s,
        "duration_label": f"{dur_s:.1f} s, 1280×720, {fps} fps (1.0× real-time)",
        "source_files": ["week5_benchmark_results.json", "cache_5hz/DFL-MAT-J03WMX P2"],
        "dataset": f"DFL-MAT-J03WMX Period 2 ({ts_seq[0]:.1f}–{ts_seq[-1]:.1f} s, target {eid_short})",
        "method": f"B5_all_history prior vs B5_neg_ev (p_det={pdet}, realistic_primary uncertain camera)",
        "camera_policy": replay["policy_id"],
        "split": "DFL-MAT-J03WMX held-out episode",
        "shows_ground_truth": True,
        "synthetic_camera_or_dropout": True,
        "caption": f"Tracking-based simulated-camera replay on DFL-MAT-J03WMX Period 2 ({eid_short}): as B5's prior mean leaks inside the camera frustum while the player is off-screen, probabilistic negative evidence smoothly reweights nodes outside the noisy estimated frustum (blue dashed), reducing FOV mass and positional error without hard clipping. Gold star = evaluation-only GT.",
    }


def build_week5_showcase(
    *,
    repo_root: Path,
    norm_root: Path,
    out_dir: Path,
    zip_path: Path,
    skip_animation: bool = False,
    skip_zip: bool = False,
) -> dict[str, Any]:
    w2 = json.loads((norm_root / "week2_outputs/week2_benchmark_results.json").read_text(encoding="utf-8"))
    w4 = json.loads((norm_root / "week4_outputs/week4_benchmark_results.json").read_text(encoding="utf-8"))
    w5 = json.loads((norm_root / "week5_outputs/week5_benchmark_results.json").read_text(encoding="utf-8"))

    commit_sha = _git_head_sha(repo_root)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    gen_cmd = ".\\.venv312\\Scripts\\python.exe research/real_data/visualisation/build_week5_showcase.py"

    img_dir = out_dir / "images"
    vid_dir = out_dir / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[W5 Showcase] Loading DFL-MAT-J03WMX P2 replay & generating 6 figures (PNG + SVG)...", flush=True)
    replay = _load_j03wmx_p2_week5_replay(norm_root, w2, w4, w5)
    figs = [
        _fig01_method_comparison(w5, img_dir),
        _fig02_per_match_improvement(w5, img_dir),
        _fig03_posterior_update_mechanism(replay, img_dir),
        _fig04_horizon_and_calibration(w5, img_dir),
        _fig05_ablations_robustness(w5, img_dir),
        _fig06_failure_cases_week5(replay, w5, img_dir),
    ]
    vids = []
    if not skip_animation:
        print("[W5 Showcase] Rendering 1280x720 MP4 + GIF animation...", flush=True)
        vids.append(_render_week5_animation(replay, vid_dir))

    off = VIS_CAMERA_EXCLUDED
    inf = VIS_IN_FOV_DETECTOR_MISS
    d5 = w5["dfl_lomo_summary"]["B5_all_history"][off]
    d5n = w5["dfl_lomo_summary"]["B5_neg_ev"][off]
    d5n_in = w5["dfl_lomo_summary"]["B5_neg_ev"][inf]
    d5_in = w5["dfl_lomo_summary"]["B5_all_history"][inf]
    dh_in = w5["dfl_lomo_summary"]["B5_hard_fov_mask_diag"][inf]
    m5 = w5["metrica_zero_shot_summary"]["B5_all_history"][off]
    m5n = w5["metrica_zero_shot_summary"]["B5_neg_ev"][off]

    summary_cards = [
        {
            "label": "DFL LOMO Point FOV Viol",
            "value": f"{100*d5['point_fov_violation_rate']['mean']:.1f}% → {100*d5n['point_fov_violation_rate']['mean']:.1f}%",
            "sub": f"Mass in true V_t: {100*d5['mean_mass_in_true_fov']['mean']:.1f}% → {100*d5n['mean_mass_in_true_fov']['mean']:.1f}% (uncertain camera)",
        },
        {
            "label": "DFL LOMO Off-Screen Quality",
            "value": f"MDE {d5['mde_m']['mean']:.2f} → {d5n['mde_m']['mean']:.2f} m",
            "sub": f"ES {d5['energy_score_m']['mean']:.2f} → {d5n['energy_score_m']['mean']:.2f} m | NLL {d5['nll_exact_nats']['mean']:.2f} → {d5n['nll_exact_nats']['mean']:.2f}",
        },
        {
            "label": "Metrica Zero-Shot (0 Tuning)",
            "value": f"MDE {m5['mde_m']['mean']:.2f} → {m5n['mde_m']['mean']:.2f} m",
            "sub": f"PtFOV {100*m5['point_fov_violation_rate']['mean']:.1f}% → {100*m5n['point_fov_violation_rate']['mean']:.1f}% | ES {m5['energy_score_m']['mean']:.2f} → {m5n['energy_score_m']['mean']:.2f} m",
        },
        {
            "label": "In-FOV Detector Miss Safety",
            "value": f"NLL {d5_in['nll_exact_nats']['mean']:.2f} → {d5n_in['nll_exact_nats']['mean']:.2f}",
            "sub": f"Soft NegEv stays safe vs. Hard Mask explosion ({dh_in['nll_exact_nats']['mean']:.2f} nats!)",
        },
    ]

    fig_by_id = {f["id"]: f for f in figs}
    def _fi(fid: str, badges: list[dict[str, str]], *, wide: bool = False) -> dict[str, Any]:
        f = fig_by_id[fid]
        return {
            "kind": "figure", "title": f["title"], "png": f["png"], "svg": f["svg"],
            "caption": f["caption"], "badges": badges, "wide": wide,
            "provenance_note": f"Sources: {', '.join(f['source_files'])} | Split: {f['split']} | Policy: {f['camera_policy']} | GT shown: {'Yes (eval-only)' if f['shows_ground_truth'] else 'Metrics only'}",
        }

    sections: list[dict[str, Any]] = [
        {
            "id": "mechanism-and-video",
            "nav_label": "Mechanism & Replay",
            "title": "1. How Camera-Aware Probabilistic Negative Evidence Works",
            "intro": "Visualizing the uncertain-camera non-detection likelihood P(D_t=0 | x) = 1 − q_t(x)·p_det on real DFL-MAT-J03WMX sequences.",
            "single_col": True,
            "items": [
                _fi("w5_fig03_posterior_update", [{"kind": "sim", "text": "Uncertain Est. Camera"}, {"kind": "gt", "text": "Eval-Only GT"}], wide=True),
            ] + [
                {
                    "kind": "video", "title": v["title"], "mp4": v["mp4"], "gif": v["gif"], "poster": v["poster"],
                    "duration_label": v["duration_label"], "caption": v["caption"],
                    "badges": [{"kind": "sim", "text": "Simulated Camera Replay"}, {"kind": "gt", "text": "Eval-Only GT"}],
                    "wide": True,
                    "provenance_note": f"Sequence: {v['dataset']} | Method: {v['method']} | Policy: {v['camera_policy']}",
                }
                for v in vids
            ],
        },
        {
            "id": "benchmark-results",
            "nav_label": "Benchmark Results",
            "title": "2. DFL LOMO & Metrica Zero-Shot Benchmark Results",
            "intro": "Simultaneous evaluation of off-screen positional quality, camera consistency, and in-FOV detector-miss safety.",
            "single_col": False,
            "items": [
                _fi("w5_fig01_method_comparison", [{"kind": "bench", "text": "DFL LOMO + Metrica ZS"}, {"kind": "audit", "text": "Hard Mask & ShufCam Controls"}], wide=True),
                _fi("w5_fig02_per_match", [{"kind": "bench", "text": "All 10 Matches"}]),
                _fi("w5_fig04_horizon_calibration", [{"kind": "bench", "text": "0.4–8.0 s & HDR"}]),
            ],
        },
        {
            "id": "ablations-and-failures",
            "nav_label": "Ablations & Failures",
            "title": "3. Robustness Ablations (A–D) & Candid Failure Cases",
            "intro": "Stress-testing p_det, camera calibration noise, boundary-uncertainty mismatch, 0%–25% detector dropout, 4 camera policies, and failure modes.",
            "single_col": True,
            "items": [
                _fi("w5_fig05_ablations", [{"kind": "audit", "text": "Ablations A–D (J03WMX)"}], wide=True),
                _fi("w5_fig06_failure_cases", [{"kind": "gt", "text": "Eval-Only GT"}, {"kind": "sim", "text": "Failure Audit"}], wide=True),
            ],
        },
    ]

    html_text = render_offline_gallery_html(
        title="GoalX Week 5 — Camera-Aware Negative Evidence & Visibility-Consistent Filtering",
        subtitle="Testing whether uncertain-camera probabilistic non-detection likelihoods improve camera consistency without sacrificing positional accuracy, calibration, or in-FOV detector-miss safety.",
        commit_sha=commit_sha,
        generated_at=generated_at,
        summary_cards=summary_cards,
        overview_bullets=[
            "<strong>Sanitized Uncertain Camera Input:</strong> Estimators receive ONLY <code>EstimatedCameraObservation</code> perturbed by a causal AR(1) homography noise model (<code>1.5 m</code> aim, <code>1.5°</code> HFOV, <code>0.5°</code> roll, <code>τ = 2 s</code>), strictly stripping simulator ball inputs and true camera polygons.",
            "<strong>Soft Probabilistic Likelihood:</strong> <code>P(D_t=0 | x) = 1 − q_t(x)·p_det</code> with projective boundary uncertainty <code>σ_uv = 0.09</code> and deterministic 9×9 Gauss-Hermite quadrature — strictly positive everywhere on <code>R²</code> so players are never deleted or hard-clipped.",
            "<strong>Dual-Objective Evaluation:</strong> Jointly evaluates <code>camera_excluded_offscreen</code> AND <code>in_fov_detector_miss</code>, proving soft negative evidence beats both the prior and hard FOV masking (which catastrophically damages NLL and in-FOV detector misses).",
            "<strong>Persistent-ID Assumption Remains Explicit:</strong> Interpreting <code>D_t=0</code> for a specific player still assumes persistent track IDs and synthetic detector dropout rather than real broadcast re-identification and visual occlusion.",
        ],
        caveat_banner="All camera frustums, AR(1) homography perturbations, and Markov detector dropouts are synthetic simulations over real DFL/IDSSE (7 matches) and Metrica (3 matches) tracking data — NOT real broadcast video. Exact-camera and hard-FOV-mask variants are explicitly labeled diagnostics, never deployable results.",
        sections=sections,
        report_links=[
            {"path": "docs/WEEK5_CAMERA_AWARE_NEGATIVE_EVIDENCE.md", "desc": "Complete Week 5 technical report (leakage audit, math, results, ablations, failure cases, conclusions)."},
            {"path": "docs/WEEK4_1_B5_SCIENTIFIC_AUDIT.md", "desc": "Week 4.1 scientific audit motivating Week 5's FOV-consistency objective."},
            {"path": "docs/EXPERIMENT_OUTPUT_STANDARD.md", "desc": "Permanent GoalX weekly visual & provenance standard."},
        ],
        repro_commands=[
            "# 1. Run full Week 5 benchmark & ablations",
            ".\\.venv312\\Scripts\\python.exe research/real_data/evaluation/week5_benchmark.py",
            "",
            "# 2. Regenerate Week 5 visual showcase (6 PNG/SVG + 1 MP4/GIF + HTML + manifest + ZIP)",
            gen_cmd,
        ],
    )
    (out_dir / "index.html").write_text(html_text, encoding="utf-8")
    (out_dir / "README.md").write_text(
        f"# GoalX Week 5 Visual Showcase\n\nOpen `index.html` locally in any browser (zero external CDN).\n\n"
        f"- Source commit: `{commit_sha}`\n- Regenerate:\n```powershell\n{gen_cmd}\n```\n",
        encoding="utf-8",
    )

    arts = []
    for f in figs:
        for fk in ("png", "svg"):
            arts.append({
                "id": f"{f['id']}_{fk}", "kind": f"figure_{fk}", "output_filename": f[fk],
                "description": f["caption"], "source_files": f["source_files"], "dataset": f["dataset"],
                "method": f["method"], "camera_policy": f["camera_policy"], "evaluation_split": f["split"],
                "commit_sha": commit_sha, "shows_ground_truth": f["shows_ground_truth"],
                "contains_synthetic_camera_or_dropout": f["synthetic_camera_or_dropout"],
                "generation_command": gen_cmd,
            })
    for v in vids:
        for fk in ("mp4", "gif", "poster"):
            arts.append({
                "id": f"{v['id']}_{fk}", "kind": f"animation_{fk}", "output_filename": v[fk],
                "description": v["caption"], "source_files": v["source_files"], "dataset": v["dataset"],
                "method": v["method"], "camera_policy": v["camera_policy"], "evaluation_split": v["split"],
                "commit_sha": commit_sha, "shows_ground_truth": v["shows_ground_truth"],
                "contains_synthetic_camera_or_dropout": v["synthetic_camera_or_dropout"],
                "duration_s": v["duration_s"], "resolution": f"{v['width']}x{v['height']}", "fps": v["fps"],
                "generation_command": gen_cmd,
            })

    manifest = {
        "showcase_id": "goalx_week5_camera_aware_negative_evidence",
        "title": "GoalX Week 5 — Camera-Aware Negative Evidence & Visibility-Consistent Filtering",
        "generated_at_utc": generated_at,
        "source_commit_sha": commit_sha,
        "index_html": "index.html",
        "readme": "README.md",
        "zip_archive": str(zip_path.as_posix()),
        "counts": {
            "png_figures": len(figs), "svg_figures": len(figs),
            "mp4_videos": len(vids), "gif_previews": len(vids),
            "total_artifact_entries": len(arts),
        },
        "artifacts": arts,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if not skip_zip:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in sorted(out_dir.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(Path("week5") / p.relative_to(out_dir)))

    print(f"[W5 Showcase] Complete -> {out_dir / 'index.html'}", flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build Week 5 visual showcase.")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out-dir", default="reports/visualizations/week5")
    p.add_argument("--zip-path", default="reports/visualizations/GoalX_Week5_Negative_Evidence.zip")
    p.add_argument("--skip-animation", action="store_true")
    p.add_argument("--skip-zip", action="store_true")
    a = p.parse_args()
    build_week5_showcase(
        repo_root=Path(__file__).resolve().parents[3],
        norm_root=Path(a.normalized_root),
        out_dir=Path(a.out_dir),
        zip_path=Path(a.zip_path),
        skip_animation=a.skip_animation,
        skip_zip=a.skip_zip,
    )


if __name__ == "__main__":
    main()
