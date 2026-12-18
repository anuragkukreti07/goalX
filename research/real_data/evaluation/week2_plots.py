"""Generate all 7 Week 2 visual diagnostics (including an explicit off-screen failure case).

Plots written to Git-ignored `data/external/normalized/week2_outputs/plots/`:
1. `01_projective_frustum_dfl_j03wmx.png`: Full-pitch DFL view with projective trapezoid & visibility categories.
2. `02_projective_frustum_metrica_g1.png`: Full-pitch Metrica view with projective trapezoid & visibility categories.
3. `03_camera_pan_zoom_lag.png`: Ball vs camera aim X/Y and smooth HFOV zoom lag over a 45 s DFL window.
4. `04_offscreen_distribution_b3_vs_b4.png`: Off-screen prediction distribution (B3 Gaussian vs B4 multimodal FOV-complement particles).
5. `05_episode_b1_b4_comparison.png`: Direct B1–B4 comparison across a representative exit/re-entry episode.
6. `06_failure_case_offscreen_turn.png`: Candid failure case where an off-screen player abruptly changes direction/sprints.
7. `07_horizon_error_and_calibration.png`: Error vs prediction horizon and HDR calibration/sharpness across DFL LOMO & Metrica zero-shot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.kinematic import (
    B1Config,
    B2Config,
    B3Config,
    B4Config,
    B4_METHOD_ID,
    run_b1_last_observed,
    run_b2_windowed_damped_cv,
    run_b3_ou_kalman,
    run_b4_ou_kalman_fov_complement,
)
from evaluation.data_loader import load_period_tracking
from visibility.policies import DEFAULT_CAMERA_POLICIES, simulate_camera_trajectory
from visibility.visibility_sim import (
    DetectorDropoutConfig,
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
    VIS_VISIBLE_DETECTED,
    simulate_visibility_labels,
)


def _draw_pitch(ax, pitch_l: float = 105.0, pitch_w: float = 68.0) -> None:
    ax.set_facecolor("#1e4d2b")
    lc = "white"
    ax.add_patch(patches.Rectangle((0, 0), pitch_l, pitch_w, fill=False, edgecolor=lc, lw=1.1))
    ax.plot([pitch_l / 2, pitch_l / 2], [0, pitch_w], color=lc, lw=1.0)
    ax.add_patch(patches.Circle((pitch_l / 2, pitch_w / 2), 9.15, fill=False, edgecolor=lc, lw=1.0))
    ax.add_patch(patches.Rectangle((0, (pitch_w - 40.32) / 2), 16.5, 40.32, fill=False, edgecolor=lc, lw=1.0))
    ax.add_patch(patches.Rectangle((pitch_l - 16.5, (pitch_w - 40.32) / 2), 16.5, 40.32, fill=False, edgecolor=lc, lw=1.0))
    ax.set_xlim(-3, pitch_l + 3)
    ax.set_ylim(pitch_w + 3, -3)
    ax.set_aspect("equal")
    ax.set_xlabel("x_m (left -> right)")
    ax.set_ylabel("y_m (top -> bottom)")


def _draw_cov_ellipse(ax, mean: np.ndarray, cov: np.ndarray, *, quantile: float = 4.6052, color: str = "#38bdf8", ls: str = "-", label: str | None = None):
    vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
    vals = np.maximum(vals, 1e-6)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w = 2.0 * np.sqrt(quantile * vals[1])
    h = 2.0 * np.sqrt(quantile * vals[0])
    ell = patches.Ellipse(xy=(mean[0], mean[1]), width=w, height=h, angle=angle, fill=False, edgecolor=color, lw=1.8, linestyle=ls, label=label)
    ax.add_patch(ell)


def _plot_frustum_snapshot(pdata, cam_sub, cats, step_idx: int, title: str, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    _draw_pitch(ax, pdata.pitch_length_m, pdata.pitch_width_m)

    cs = cam_sub[step_idx]
    poly_patch = patches.Polygon(cs.visible_polygon_pitch, closed=True, facecolor="#fef08a", edgecolor="#facc15", alpha=0.22, lw=2.2, label="Projective Camera FOV")
    ax.add_patch(poly_patch)

    style_map = {
        VIS_VISIBLE_DETECTED: ("#22c55e", "o", "Visible & detected"),
        VIS_IN_FOV_DETECTOR_MISS: ("#f97316", "D", "In-FOV detector miss"),
        VIS_CAMERA_EXCLUDED: ("#ef4444", "X", "Camera-excluded off-screen"),
    }
    plotted_labels = set()
    for i in range(len(pdata.entity_ids)):
        if not pdata.gt_available[step_idx, i]:
            continue
        cat = str(cats[step_idx, i])
        if cat not in style_map:
            continue
        col, mk, lbl = style_map[cat]
        use_lbl = lbl if lbl not in plotted_labels else None
        plotted_labels.add(lbl)
        x, y = pdata.positions_xy[step_idx, i]
        ax.scatter([x], [y], c=col, marker=mk, s=75, edgecolors="white", linewidths=0.8, zorder=5, label=use_lbl)

    if cs.ball_input_x_m is not None and cs.ball_input_y_m is not None:
        ax.scatter([cs.ball_input_x_m], [cs.ball_input_y_m], c="#facc15", edgecolors="black", s=95, zorder=7, label="Ball (camera driver)")
    ax.scatter([cs.aim_x_m], [cs.aim_y_m], c="white", marker="+", s=120, linewidths=2.0, zorder=8, label="Camera aim point")

    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title(f"{title} | t={cs.timestamp_s:.1f}s | HFOV={cs.hfov_deg:.1f}° | area={cs.visible_area_m2:.0f} m²", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def generate_week2_plots(results_json: str | Path, norm_root: str | Path, out_dir: str | Path) -> dict[str, object]:
    res = json.loads(Path(results_json).read_text(encoding="utf-8"))
    norm = Path(norm_root)
    plots_dir = Path(out_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = norm / "cache_5hz"

    cfg = res["config"]
    policy = DEFAULT_CAMERA_POLICIES[cfg["primary_camera_policy"]]
    drop_cfg = DetectorDropoutConfig(**cfg["detector_dropout"])
    seed = int(cfg["seed"])

    b1_cfg = B1Config(**res["metrica_zero_shot_consensus_params"]["B1_last_observed"])
    b2_cfg = B2Config(**res["metrica_zero_shot_consensus_params"]["B2_windowed_damped_cv"])
    b3_cfg = B3Config(**res["metrica_zero_shot_consensus_params"]["B3_ou_kalman"])
    b4_cfg = B4Config(
        b3=b3_cfg,
        n_particles=int(cfg["b4_particles"]),
        pitch_margin_m=float(cfg.get("b4_support_margin_m", 5.0)),
        seed=seed + 500,
    )

    # Load DFL J03WMX P1 and Metrica Sample_Game_1 P1
    dfl_p1 = load_period_tracking(norm / "dfl_idsse/DFL-MAT-J03WMX/tracking_p1.csv.gz", inference_fps=5.0, cache_dir=cache_dir)
    dfl_cam = simulate_camera_trajectory(
        dfl_p1.ball_frame_ids_full, dfl_p1.ball_timestamps_full, dfl_p1.ball_xy_full, dfl_p1.ball_observed_full,
        policy, pitch_length_m=dfl_p1.pitch_length_m, pitch_width_m=dfl_p1.pitch_width_m,
        seed=seed + 101 + sum(ord(c) for c in "DFL-MAT-J03WMX"),
        emit_indices=dfl_p1.sample_indices_in_full,
    )
    dfl_cats, dfl_obs = simulate_visibility_labels(
        dfl_p1.positions_xy, dfl_p1.gt_available, dfl_cam,
        dropout_cfg=DetectorDropoutConfig(miss_rate=drop_cfg.miss_rate, mean_burst_steps=drop_cfg.mean_burst_steps, seed=drop_cfg.seed + 131 + sum(ord(c) for c in "DFL-MAT-J03WMX")),
    )

    met_p1 = load_period_tracking(norm / "metrica/Sample_Game_1/tracking_p1.csv.gz", inference_fps=5.0, cache_dir=cache_dir)
    met_cam = simulate_camera_trajectory(
        met_p1.ball_frame_ids_full, met_p1.ball_timestamps_full, met_p1.ball_xy_full, met_p1.ball_observed_full,
        policy, pitch_length_m=met_p1.pitch_length_m, pitch_width_m=met_p1.pitch_width_m,
        seed=seed + 101 + sum(ord(c) for c in "Sample_Game_1"),
        emit_indices=met_p1.sample_indices_in_full,
    )
    met_cats, _ = simulate_visibility_labels(
        met_p1.positions_xy, met_p1.gt_available, met_cam,
        dropout_cfg=DetectorDropoutConfig(miss_rate=drop_cfg.miss_rate, mean_burst_steps=drop_cfg.mean_burst_steps, seed=drop_cfg.seed + 131 + sum(ord(c) for c in "Sample_Game_1")),
    )

    # 1 & 2: Projective frustum snapshots with all 3 visibility states
    # Find a DFL frame containing at least 1 in-FOV miss and >=4 camera-excluded players
    snap_dfl = next(
        (t for t in range(100, len(dfl_cam)) if np.any(dfl_cats[t] == VIS_IN_FOV_DETECTOR_MISS) and np.sum(dfl_cats[t] == VIS_CAMERA_EXCLUDED) >= 5),
        250,
    )
    _plot_frustum_snapshot(dfl_p1, dfl_cam, dfl_cats, snap_dfl, "DFL J03WMX (Synthetic Medium Broadcast Policy)", plots_dir / "01_projective_frustum_dfl_j03wmx.png")

    snap_met = next(
        (t for t in range(100, len(met_cam)) if np.any(met_cats[t] == VIS_IN_FOV_DETECTOR_MISS) and np.sum(met_cats[t] == VIS_CAMERA_EXCLUDED) >= 5 and met_cam[t].ball_input_x_m is not None),
        250,
    )
    _plot_frustum_snapshot(met_p1, met_cam, met_cats, snap_met, "Metrica Sample_Game_1 (Synthetic Medium Broadcast Policy)", plots_dir / "02_projective_frustum_metrica_g1.png")

    # 3: Camera pan/zoom lag over a 45-second window (225 steps at 5 Hz)
    t_lo, t_hi = 150, 375
    ts_w = dfl_p1.timestamps_s[t_lo:t_hi]
    bx_w = [c.ball_input_x_m for c in dfl_cam[t_lo:t_hi]]
    ax_w = [c.aim_x_m for c in dfl_cam[t_lo:t_hi]]
    hfov_w = [c.hfov_deg for c in dfl_cam[t_lo:t_hi]]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    ax1.plot(ts_w, bx_w, color="#f59e0b", lw=1.6, label="Ball X (driver)")
    ax1.plot(ts_w, ax_w, color="#2563eb", lw=2.0, label="Camera Aim X (causal lag)")
    ax1.set_ylabel("Pitch X (m)")
    ax1.set_title("Synthetic Broadcast Camera Pan & Zoom Lag (DFL J03WMX, 45 s window)", fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)
    ax2.plot(ts_w, hfov_w, color="#10b981", lw=2.0, label="Horizontal FOV (deg)")
    ax2.set_ylabel("HFOV (deg)")
    ax2.set_xlabel("Period 1 Elapsed Time (s)")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "03_camera_pan_zoom_lag.png", dpi=150)
    plt.close(fig)

    # Find one representative good off-screen episode AND one candid failure case (large off-screen turn/error)
    episodes = []
    for i in range(len(dfl_p1.entity_ids)):
        cats_i = dfl_cats[:, i]
        k = 20
        while k < min(len(cats_i) - 40, 3500):
            if cats_i[k] == VIS_CAMERA_EXCLUDED and cats_i[k - 1] == VIS_VISIBLE_DETECTED:
                end_k = k
                while end_k < len(cats_i) and cats_i[end_k] == VIS_CAMERA_EXCLUDED:
                    end_k += 1
                dur_steps = end_k - k
                if 15 <= dur_steps <= 40 and end_k < len(cats_i) and cats_i[end_k] == VIS_VISIBLE_DETECTED:
                    # Measure actual ground-truth displacement during hidden interval
                    gt_disp = float(np.linalg.norm(dfl_p1.positions_xy[end_k - 1, i] - dfl_p1.positions_xy[k - 1, i]))
                    episodes.append((i, k, end_k, dur_steps, gt_disp))
                k = end_k + 1
            else:
                k += 1

    # Pick a typical moderate-displacement episode and a high-displacement failure episode
    episodes.sort(key=lambda e: e[4])
    rep_ep = episodes[len(episodes) // 2]
    fail_ep = episodes[-1]  # largest hidden displacement / direction sprint (candid failure case!)

    def _run_episode(ep_tuple):
        ent_i, k_start, k_end, _, _ = ep_tuple
        s = max(0, k_start - 15)
        e = min(len(dfl_p1.frame_ids), k_end + 10)
        fids = dfl_p1.frame_ids[s:e]
        ts = dfl_p1.timestamps_s[s:e]
        o_xy = dfl_obs[s:e, ent_i]
        v_cats = dfl_cats[s:e, ent_i]
        c_slice = dfl_cam[s:e]
        gt_xy = dfl_p1.positions_xy[s:e, ent_i]
        eid = dfl_p1.entity_ids[ent_i]
        p_b1 = run_b1_last_observed(match_id="DFL-MAT-J03WMX", period=1, entity_id=eid, frame_ids=fids, timestamps_s=ts, obs_xy=o_xy, visibility_categories=v_cats, cfg=b1_cfg)
        p_b2 = run_b2_windowed_damped_cv(match_id="DFL-MAT-J03WMX", period=1, entity_id=eid, frame_ids=fids, timestamps_s=ts, obs_xy=o_xy, visibility_categories=v_cats, cfg=b2_cfg)
        p_b3 = run_b3_ou_kalman(match_id="DFL-MAT-J03WMX", period=1, entity_id=eid, frame_ids=fids, timestamps_s=ts, obs_xy=o_xy, visibility_categories=v_cats, cfg=b3_cfg)
        p_b4 = run_b4_ou_kalman_fov_complement(match_id="DFL-MAT-J03WMX", period=1, entity_id=eid, frame_ids=fids, timestamps_s=ts, obs_xy=o_xy, visibility_categories=v_cats, camera_states=c_slice, cfg=b4_cfg)
        return eid, k_start - s, k_end - s, ts, gt_xy, c_slice, p_b1, p_b2, p_b3, p_b4

    # 4 & 5: Representative off-screen distribution + B1-B4 comparison
    eid_r, r_s, r_e, ts_r, gt_r, cam_r, rb1, rb2, rb3, rb4 = _run_episode(rep_ep)
    mid_idx = (r_s + r_e) // 2

    fig, ax = plt.subplots(figsize=(11, 7))
    _draw_pitch(ax)
    ax.add_patch(patches.Polygon(cam_r[mid_idx].visible_polygon_pitch, closed=True, facecolor="#fef08a", edgecolor="#facc15", alpha=0.22, lw=2.0, label="Camera FOV V_t"))
    _draw_cov_ellipse(ax, rb3[mid_idx].mean_xy, rb3[mid_idx].cov_xy, quantile=4.6052, color="#38bdf8", ls="--", label="B3 OU-Kalman 90% Ellipse")
    ax.scatter([rb3[mid_idx].mean_xy[0]], [rb3[mid_idx].mean_xy[1]], c="#38bdf8", marker="^", s=95, edgecolors="black", zorder=6, label="B3 Mean")
    if rb4[mid_idx].samples_xy is not None:
        ax.scatter(rb4[mid_idx].samples_xy[:, 0], rb4[mid_idx].samples_xy[:, 1], c="#c084fc", s=16, alpha=0.55, zorder=5, label="B4 Oracle FOV Particles (M=256)")
    ax.scatter([rb4[mid_idx].mean_xy[0]], [rb4[mid_idx].mean_xy[1]], c="#a855f7", marker="s", s=95, edgecolors="white", zorder=7, label="B4 Oracle Mean")
    ax.scatter([gt_r[mid_idx, 0]], [gt_r[mid_idx, 1]], c="#22c55e", marker="*", s=200, edgecolors="black", zorder=9, label="Hidden Ground Truth")
    ax.plot(gt_r[: mid_idx + 1, 0], gt_r[: mid_idx + 1, 1], color="white", lw=1.5, ls=":", alpha=0.85, label="True Trajectory to t")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title(f"Off-Screen Predictive Distribution: B3 vs B4 Oracle Ablation ({eid_r.split(':')[-1]}, age={rb4[mid_idx].evidence_age_s:.1f}s)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "04_offscreen_distribution_b3_vs_b4.png", dpi=150)
    plt.close(fig)

    # 5: B1–B4 error vs time across exit/re-entry episode
    rel_t = ts_r - ts_r[r_s]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    _draw_pitch(ax1)
    ax1.add_patch(patches.Polygon(cam_r[mid_idx].visible_polygon_pitch, closed=True, facecolor="#fef08a", edgecolor="#facc15", alpha=0.18, lw=1.5, label="Mid-Episode FOV"))
    ax1.plot(gt_r[:, 0], gt_r[:, 1], color="white", lw=2.2, label="Ground Truth")
    for lbl, preds, col in (("B1 Last-Obs", rb1, "#94a3b8"), ("B2 Damped-CV", rb2, "#fb923c"), ("B3 OU-Kalman", rb3, "#38bdf8"), ("B4 OU+FOV", rb4, "#c084fc")):
        xs = [p.mean_xy[0] for p in preds[r_s:r_e]]
        ys = [p.mean_xy[1] for p in preds[r_s:r_e]]
        ax1.plot(xs, ys, color=col, lw=1.8, label=lbl)
    ax1.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    ax1.set_title("Exit/Re-entry Trajectory Comparison")

    for lbl, preds, col in (("B1 Last-Obs", rb1, "#64748b"), ("B2 Damped-CV", rb2, "#f97316"), ("B3 OU-Kalman", rb3, "#0284c7"), ("B4 OU+FOV", rb4, "#9333ea")):
        errs = [float(np.linalg.norm(preds[k].mean_xy - gt_r[k])) for k in range(len(preds))]
        ax2.plot(rel_t, errs, color=col, lw=2.0, label=lbl)
    ax2.axvspan(0.0, rel_t[r_e - 1], color="#fee2e2", alpha=0.5, label="Camera-excluded interval")
    ax2.set_xlabel("Seconds Since Camera Exit")
    ax2.set_ylabel("Displacement Error (m)")
    ax2.set_title("B1–B4 Error Over Exit/Re-entry Episode")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "05_episode_b1_b4_comparison.png", dpi=150)
    plt.close(fig)

    # 6: Candid failure case (high-displacement unseen sprint / turn)
    eid_f, f_s, f_e, ts_f, gt_f, cam_f, fb1, fb2, fb3, fb4 = _run_episode(fail_ep)
    f_end_idx = f_e - 1
    fig, ax = plt.subplots(figsize=(11, 7))
    _draw_pitch(ax)
    ax.add_patch(patches.Polygon(cam_f[f_end_idx].visible_polygon_pitch, closed=True, facecolor="#fef08a", edgecolor="#facc15", alpha=0.20, lw=2.0, label="Camera FOV at End of Episode"))
    ax.plot(gt_f[:f_e, 0], gt_f[:f_e, 1], color="white", lw=2.4, label="Ground Truth (off-screen sprint/turn)")
    ax.scatter([gt_f[f_s - 1, 0]], [gt_f[f_s - 1, 1]], c="#22c55e", s=90, edgecolors="black", zorder=7, label="Last Visible Point")
    ax.scatter([gt_f[f_end_idx, 0]], [gt_f[f_end_idx, 1]], c="#ef4444", marker="*", s=220, edgecolors="black", zorder=9, label="True Position at Horizon End")
    if fb4[f_end_idx].samples_xy is not None:
        ax.scatter(fb4[f_end_idx].samples_xy[:, 0], fb4[f_end_idx].samples_xy[:, 1], c="#c084fc", s=16, alpha=0.55, zorder=5, label="B4 Particles")
    for lbl, preds, col in (("B2 Damped-CV", fb2, "#fb923c"), ("B3 OU-Kalman", fb3, "#38bdf8"), ("B4 OU+FOV", fb4, "#a855f7")):
        err_end = float(np.linalg.norm(preds[f_end_idx].mean_xy - gt_f[f_end_idx]))
        ax.scatter([preds[f_end_idx].mean_xy[0]], [preds[f_end_idx].mean_xy[1]], c=col, s=100, edgecolors="black", zorder=8, label=f"{lbl} End (err={err_end:.1f}m)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_title(f"Candid Failure Case: Unobserved Off-Screen Sprint ({eid_f.split(':')[-1]}, age={fb4[f_end_idx].evidence_age_s:.1f}s, GT disp={fail_ep[4]:.1f}m)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "06_failure_case_offscreen_turn.png", dpi=150)
    plt.close(fig)

    # 7: Horizon error & HDR calibration/sharpness summary across DFL LOMO + Metrica zero-shot
    lomo = res["dfl_lomo_summary"]
    met_sum = res["metrica_zero_shot_summary"]
    horizons = [str(h) for h in cfg["horizons_s"]]
    h_vals = [float(h) for h in horizons]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    method_styles = [
        ("B1_last_observed", "B1 Last-Obs", "#64748b", "o"),
        ("B2_windowed_damped_cv", "B2 Damped-CV", "#f97316", "s"),
        ("B3_ou_kalman", "B3 OU-Kalman", "#0284c7", "^"),
        (B4_METHOD_ID, "B4 Oracle FOV Ablation", "#9333ea", "D"),
    ]
    for m_key, lbl, col, mk in method_styles:
        means = [lomo[m_key][VIS_CAMERA_EXCLUDED]["by_horizon"][h]["mde_mean"] for h in horizons]
        stds = [lomo[m_key][VIS_CAMERA_EXCLUDED]["by_horizon"][h]["mde_std"] for h in horizons]
        ax1.errorbar(h_vals, means, yerr=stds, color=col, marker=mk, lw=2.0, capsize=3, label=f"{lbl} (DFL LOMO)")
    ax1.set_xlabel("Off-Screen Prediction Horizon (s)")
    ax1.set_ylabel("Match-Mean MDE (m)")
    ax1.set_title("Off-Screen Error vs Horizon (DFL 7-Match LOMO)", fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # Panel 2: Calibration (50/80/90% empirical vs nominal) with 90% HDR area annotated
    nom = [0.50, 0.80, 0.90]
    ax2.plot([0.45, 0.95], [0.45, 0.95], "k--", lw=1.2, label="Ideal calibration")
    for m_key, lbl, col, mk in method_styles:
        emp = [lomo[m_key][VIS_CAMERA_EXCLUDED]["hdr_coverage"][k]["mean"] for k in ("50", "80", "90")]
        area90 = lomo[m_key][VIS_CAMERA_EXCLUDED]["hdr_area_m2"]["90"]["mean"]
        ax2.plot(nom, emp, color=col, marker=mk, lw=2.0, label=f"{lbl} (A90={area90:.0f} m²)")
    ax2.set_xlabel("Nominal HDR Level")
    ax2.set_ylabel("Empirical Coverage (DFL LOMO)")
    ax2.set_title("Uncertainty Calibration vs Sharpness (90% HDR Area)", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(plots_dir / "07_horizon_error_and_calibration.png", dpi=150)
    plt.close(fig)

    manifest = {
        "plots_dir": str(plots_dir),
        "representative_episode": {"entity_id": eid_r, "hidden_gt_displacement_m": round(rep_ep[4], 2), "duration_s": round(rep_ep[3] / 5.0, 1)},
        "failure_case_episode": {"entity_id": eid_f, "hidden_gt_displacement_m": round(fail_ep[4], 2), "duration_s": round(fail_ep[3] / 5.0, 1)},
        "files": sorted(p.name for p in plots_dir.glob("*.png")),
    }
    print("[Week2Plots]", json.dumps(manifest, indent=2), flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Week 2 visual diagnostics.")
    p.add_argument("--results", default="data/external/normalized/week2_outputs/week2_benchmark_results.json")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out-dir", default="data/external/normalized/week2_outputs")
    a = p.parse_args()
    generate_week2_plots(a.results, a.normalized_root, a.out_dir)


if __name__ == "__main__":
    main()
