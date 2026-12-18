"""Generate 4 data-driven 1280x720 MP4 football-pitch animations + lightweight GIF previews.

Every frame corresponds to an exact 5 Hz normalized tracking timestamp from `DFL-MAT-J03WMX` Period 2
under the locked `medium_broadcast` synthetic camera policy (5 fps = 1.0x real-time, zero fabricated frames).
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visibility.visibility_sim import (
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
    VIS_VISIBLE_DETECTED,
)
from visualisation.pitch_theme import (
    PALETTE,
    draw_football_pitch,
    draw_gaussian_hdr,
)


ANIMATION_SPECS: list[dict[str, Any]] = [
    {
        "id": "anim01_full_pitch_reconstruction",
        "stem": "01_full_pitch_state_reconstruction",
        "title": "Animation 1: Full-Pitch State Reconstruction & Camera Exit",
        "subtitle": "DFL-MAT-J03WMX P2 | Target DFL-OBJ-0002AU | Moving Broadcast Frustum + B2 vs. B5 (W4)",
        "tag": "0002AU",
        "t_start": 1142.0,
        "t_end": 1159.0,
        "off_start": 1146.8,
        "off_end": 1156.4,
        "show_vote_rays": False,
        "show_ema": False,
        "story_note": "Full 22-player pitch view: as the camera pans away from target 0002AU, B2 stalls near exit while B5 follows the moving team block (MDE 13.96 → 6.32 m).",
    },
    {
        "id": "anim02_coordinated_team_movement",
        "stem": "02_coordinated_team_movement",
        "title": "Animation 2: Coordinated Team Movement (Why Team Context Works)",
        "subtitle": "DFL-MAT-J03WMX P2 | Target DFL-OBJ-J01APO | 30.0 m Coordinated Transition",
        "tag": "J01APO",
        "t_start": 488.0,
        "t_end": 504.0,
        "off_start": 492.0,
        "off_end": 501.6,
        "show_vote_rays": True,
        "show_ema": False,
        "story_note": "Coordinated team shift: visible teammates move in unison and vote B5 cleanly along the hidden 30 m sprint (B2 end err 23.1 m → B5 end err 2.5 m).",
    },
    {
        "id": "anim03_counter_formation_failure",
        "stem": "03_counter_formation_failure",
        "title": "Animation 3: Counter-Formation Individual-Run Failure",
        "subtitle": "DFL-MAT-J03WMX P2 | Target DFL-OBJ-0002F5 | Documented +6.80 m B5 Regression",
        "tag": "0002F5",
        "t_start": 2051.0,
        "t_end": 2067.0,
        "off_start": 2055.6,
        "off_end": 2065.2,
        "show_vote_rays": True,
        "show_ema": True,
        "story_note": "Candid failure case: target breaks 28.2 m against team structure while 9.5 visible teammates pull both B5 (W4) and B5 (EMA-60s) backwards.",
    },
    {
        "id": "anim04_goalkeeper_failure",
        "stem": "04_goalkeeper_late_push_failure",
        "title": "Animation 4: Goalkeeper Late Attacking Push Failure",
        "subtitle": "DFL-MAT-J03WMX P2 | GK DFL-OBJ-0002DR | Rigid Unit-Gain Drag",
        "tag": "0002DR",
        "t_start": 2905.0,
        "t_end": 2920.0,
        "off_start": 2909.2,
        "off_end": 2918.8,
        "show_vote_rays": True,
        "show_ema": True,
        "story_note": "Candid failure case: 9.3 outfield teammates push upfield while the goalkeeper stays in the penalty area (1.57 m move); rigid offsets drag B5 +10.8 m off target.",
    },
]


def _render_single_animation(
    replay: dict[str, Any],
    spec: dict[str, Any],
    out_vid_dir: Path,
    ffmpeg_bin: str,
    *,
    fps: int = 5,
    frame_stride: int = 1,
) -> dict[str, Any]:
    """Render one 1280x720 split-screen animation to H.264 MP4 and 640x360 GIF preview."""
    p2 = replay["pdata"]
    cams = replay["cams"]
    cats = replay["cats"]
    obs_xy = replay["obs_xy"]
    ball_obs = replay["ball_obs"]
    b2_k = replay["b2_by_key"]
    b5_k = replay["b5_w4_by_key"]
    ema_k = replay["b5_ema_by_key"]
    meta_w4 = replay["meta_w4"]

    ent_i = replay["focus_idx"][spec["tag"]]
    eid = p2.entity_ids[ent_i]
    tid = p2.team_ids[ent_i]
    n_ent = len(p2.entity_ids)

    idxs_all = np.flatnonzero((p2.timestamps_s >= spec["t_start"] - 1e-6) & (p2.timestamps_s <= spec["t_end"] + 1e-6))
    idxs = idxs_all[::frame_stride]
    ts_seq = p2.timestamps_s[idxs]

    # Precompute error timeline for this window
    err_b2 = np.full(len(idxs), np.nan)
    err_b5 = np.full(len(idxs), np.nan)
    err_em = np.full(len(idxs), np.nan)
    off_flags = np.zeros(len(idxs), dtype=bool)
    for k_i, t_idx in enumerate(idxs):
        fid = int(p2.frame_ids[t_idx])
        gt_p = p2.positions_xy[t_idx, ent_i]
        is_off = str(cats[t_idx, ent_i]) != VIS_VISIBLE_DETECTED
        off_flags[k_i] = is_off
        r2 = b2_k.get((fid, eid))
        r5 = b5_k.get((fid, eid))
        re = ema_k.get((fid, eid))
        if is_off and r2 is not None and not r2.abstained:
            err_b2[k_i] = float(np.linalg.norm(r2.mean_xy - gt_p))
        if is_off and r5 is not None and not r5.abstained:
            err_b5[k_i] = float(np.linalg.norm(r5.mean_xy - gt_p))
        if is_off and re is not None and not re.abstained:
            err_em[k_i] = float(np.linalg.norm(re.mean_xy - gt_p))

    ymax_err = float(max(12.0, np.nanmax(np.concatenate([err_b2, err_b5, [10.0]])) * 1.18))

    out_vid_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_vid_dir / f"{spec['stem']}.mp4"
    gif_path = out_vid_dir / f"{spec['stem']}.gif"
    poster_path = out_vid_dir / f"{spec['stem']}_poster.png"

    width_px, height_px = 1280, 720
    cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width_px}x{height_px}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "medium",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    # Poster snapshot index: ~80% into off-screen interval
    off_pos = np.flatnonzero(off_flags)
    poster_k = int(off_pos[int(0.8 * (len(off_pos) - 1))]) if len(off_pos) > 0 else len(idxs) // 2

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0f172a")
    gt_hist: list[np.ndarray] = []
    b2_hist: list[np.ndarray] = []
    b5_hist: list[np.ndarray] = []

    try:
        for k_i, t_idx in enumerate(idxs):
            fig.clf()
            fig.patch.set_facecolor("#0f172a")
            ts = float(p2.timestamps_s[t_idx])
            fid = int(p2.frame_ids[t_idx])
            cs = cams[t_idx]
            gt_p = p2.positions_xy[t_idx, ent_i]
            cat_i = str(cats[t_idx, ent_i])
            r2 = b2_k.get((fid, eid))
            r5 = b5_k.get((fid, eid))
            re = ema_k.get((fid, eid))
            m4 = meta_w4.get((2, fid, eid), {})

            gt_hist.append(gt_p.copy())
            if cat_i != VIS_VISIBLE_DETECTED and r2 is not None and not r2.abstained:
                b2_hist.append(r2.mean_xy.copy())
            else:
                b2_hist = []
            if cat_i != VIS_VISIBLE_DETECTED and r5 is not None and not r5.abstained:
                b5_hist.append(r5.mean_xy.copy())
            else:
                b5_hist = []

            # Layout: header strip + Left Full Pitch + Right Top Zoom + Right Bottom Error Curve
            ax_pitch = fig.add_axes([0.025, 0.085, 0.605, 0.785])
            ax_zoom = fig.add_axes([0.655, 0.455, 0.325, 0.415])
            ax_err = fig.add_axes([0.675, 0.115, 0.305, 0.275])

            # Top Title & Disclaimer Banner
            fig.text(0.025, 0.964, spec["title"], color="#ffffff", fontsize=13.2, fontweight="bold", va="top")
            fig.text(0.025, 0.922, spec["subtitle"], color="#cbd5e1", fontsize=8.6, va="top")
            fig.text(
                0.98, 0.962,
                "TRACKING-BASED SIMULATED-CAMERA REPLAY (NOT REAL VIDEO)",
                color="#fef08a", fontsize=8.3, fontweight="bold", ha="right", va="top",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#451a03", "edgecolor": "#f59e0b", "lw": 1.1},
            )
            age_s = r5.evidence_age_s if (r5 is not None and r5.evidence_age_s is not None) else 0.0
            k_tm = int(m4.get("n_coobs_teammates", 0))
            status_txt = "VISIBLE & DETECTED" if cat_i == VIS_VISIBLE_DETECTED else ("CAMERA-EXCLUDED OFF-SCREEN" if cat_i == VIS_CAMERA_EXCLUDED else "IN-FOV DETECTOR MISS")
            status_col = "#22c55e" if cat_i == VIS_VISIBLE_DETECTED else ("#ef4444" if cat_i == VIS_CAMERA_EXCLUDED else "#f97316")
            fig.text(
                0.98, 0.920,
                f"t = {ts:6.1f} s  |  Target: {status_txt}  |  Age: {age_s:4.1f} s  |  Co-obs Teammates K = {k_tm}",
                color=status_col, fontsize=8.8, fontweight="bold", ha="right", va="top",
            )

            # Collect visible/hidden players
            vis_tm, vis_op, miss_pts, hid_tm, hid_op = [], [], [], [], []
            for j in range(n_ent):
                if j == ent_i or not p2.gt_available[t_idx, j]:
                    continue
                cj = str(cats[t_idx, j])
                same_t = (p2.team_ids[j] == tid)
                if cj == VIS_VISIBLE_DETECTED:
                    (vis_tm if same_t else vis_op).append(obs_xy[t_idx, j])
                elif cj == VIS_IN_FOV_DETECTOR_MISS:
                    miss_pts.append(p2.positions_xy[t_idx, j])
                else:
                    (hid_tm if same_t else hid_op).append(p2.positions_xy[t_idx, j])

            def _render_pitch_contents(ax, zoomed: bool = False):
                draw_football_pitch(ax, p2.pitch_length_m, p2.pitch_width_m, dark_mode=True, show_axes_labels=(not zoomed))
                # Camera FOV trapezoid
                ax.add_patch(
                    patches.Polygon(
                        cs.visible_polygon_pitch, closed=True,
                        facecolor=PALETTE["fov_fill"], edgecolor=PALETTE["fov_edge"],
                        alpha=0.17, lw=1.8, zorder=1.5, label="Simulated Camera FOV V_t" if not zoomed else None,
                    )
                )
                ax.scatter([cs.aim_x_m], [cs.aim_y_m], c="#facc15", marker="+", s=70, lw=1.4, zorder=3)

                # Visible players
                if vis_tm:
                    arr = np.asarray(vis_tm)
                    ax.scatter(arr[:, 0], arr[:, 1], c=PALETTE["team_target"], s=58 if not zoomed else 72, edgecolors="white", lw=0.8, zorder=4.5, label="Visible teammates" if not zoomed else None)
                if vis_op:
                    arr = np.asarray(vis_op)
                    ax.scatter(arr[:, 0], arr[:, 1], c=PALETTE["team_opp"], s=44 if not zoomed else 55, alpha=0.72, edgecolors="white", lw=0.6, zorder=4.0, label="Visible opponents" if not zoomed else None)
                if miss_pts:
                    arr = np.asarray(miss_pts)
                    ax.scatter(arr[:, 0], arr[:, 1], facecolors="none", edgecolors=PALETTE["miss"], marker="D", s=46, lw=1.4, zorder=4.2, label="In-FOV miss (eval)" if not zoomed else None)
                # Off-screen non-target players (faded evaluation context)
                if hid_tm:
                    arr = np.asarray(hid_tm)
                    ax.scatter(arr[:, 0], arr[:, 1], facecolors="none", edgecolors=PALETTE["team_target"], s=36, alpha=0.38, lw=1.0, ls="--", zorder=3.2)
                if hid_op:
                    arr = np.asarray(hid_op)
                    ax.scatter(arr[:, 0], arr[:, 1], facecolors="none", edgecolors=PALETTE["team_opp"], s=32, alpha=0.32, lw=0.9, ls="--", zorder=3.0)

                # Camera-observable ball ONLY (masked when NaN!)
                if np.all(np.isfinite(ball_obs[t_idx])):
                    bx, by = ball_obs[t_idx]
                    ax.scatter([bx], [by], c="#ffffff", edgecolors="#0f172a", s=68, lw=1.3, zorder=9.5, label="Observable ball" if not zoomed else None)

                # Target history trail (eval-only when offscreen)
                if len(gt_hist) >= 2:
                    gh = np.asarray(gt_hist[-30:])
                    ax.plot(gh[:, 0], gh[:, 1], color=PALETTE["gt"], lw=1.8, ls=":", alpha=0.85, zorder=5.5)

                if cat_i == VIS_VISIBLE_DETECTED:
                    ax.scatter([gt_p[0]], [gt_p[1]], c="#22c55e", s=135, edgecolors="white", lw=1.8, zorder=9, label="Target (visible)" if not zoomed else None)
                else:
                    # Show vote rays from visible teammates to B5 mean when requested
                    if spec["show_vote_rays"] and vis_tm and r5 is not None and not r5.abstained:
                        for vp in vis_tm:
                            ax.plot([vp[0], r5.mean_xy[0]], [vp[1], r5.mean_xy[1]], color=PALETTE["team_target"], lw=0.75, alpha=0.32, ls="--", zorder=3.8)
                    # B2 & B5 estimates + uncertainty ellipses
                    if r2 is not None and not r2.abstained:
                        draw_gaussian_hdr(ax, r2.mean_xy, r2.cov_xy, chi2_val=4.60517, edgecolor=PALETTE["b2"], lw=1.5, ls="--", zorder=6.0)
                        if len(b2_hist) >= 2:
                            bh = np.asarray(b2_hist)
                            ax.plot(bh[:, 0], bh[:, 1], color=PALETTE["b2"], lw=1.5, alpha=0.8, zorder=6.2)
                        ax.scatter([r2.mean_xy[0]], [r2.mean_xy[1]], c=PALETTE["b2"], marker="o", s=95, edgecolors="white", lw=1.1, zorder=8.2, label="B2 Kinematic + 90% HDR" if not zoomed else None)
                    if r5 is not None and not r5.abstained:
                        draw_gaussian_hdr(ax, r5.mean_xy, r5.cov_xy, chi2_val=4.60517, edgecolor=PALETTE["b5"], facecolor=PALETTE["b5"], alpha=0.15, lw=1.9, ls="-", zorder=6.3)
                        draw_gaussian_hdr(ax, r5.mean_xy, r5.cov_xy, chi2_val=1.38629, edgecolor="#6ee7b7", lw=1.1, ls=":", zorder=6.4)
                        if len(b5_hist) >= 2:
                            bh = np.asarray(b5_hist)
                            ax.plot(bh[:, 0], bh[:, 1], color=PALETTE["b5"], lw=2.0, alpha=0.9, zorder=6.5)
                        ax.scatter([r5.mean_xy[0]], [r5.mean_xy[1]], c=PALETTE["b5"], marker="s", s=98, edgecolors="white", lw=1.1, zorder=8.5, label="B5 Team (W4) + 50/90% HDR" if not zoomed else None)
                    if spec["show_ema"] and re is not None and not re.abstained:
                        ax.scatter([re.mean_xy[0]], [re.mean_xy[1]], c=PALETTE["b5_ema"], marker="D", s=68, edgecolors="white", lw=0.9, zorder=8.6, label="B5 EMA-60s (W4.1)" if not zoomed else None)
                    # Evaluation-only hidden Ground Truth star
                    ax.scatter([gt_p[0]], [gt_p[1]], c=PALETTE["gt"], marker="*", s=220, edgecolors="#0f172a", lw=0.9, zorder=9.2, label="Eval-Only GT (hidden)" if not zoomed else None)

            # 1. Full-pitch panel
            _render_pitch_contents(ax_pitch, zoomed=False)
            ax_pitch.legend(
                loc="lower center", bbox_to_anchor=(0.5, -0.105), ncol=4, fontsize=7.6,
                facecolor="#1e293b", edgecolor="#475569", labelcolor="#f8fafc", framealpha=0.95,
            )

            # 2. Zoomed target-context panel
            _render_pitch_contents(ax_zoom, zoomed=True)
            pts_focus = [gt_p]
            if cat_i != VIS_VISIBLE_DETECTED and r2 is not None and not r2.abstained:
                pts_focus.append(r2.mean_xy)
            if cat_i != VIS_VISIBLE_DETECTED and r5 is not None and not r5.abstained:
                pts_focus.append(r5.mean_xy)
            c_xy = np.mean(np.asarray(pts_focus), axis=0)
            span_x = max(24.0, float(np.ptp([p[0] for p in pts_focus])) * 0.8 + 14.0)
            span_y = span_x * (0.415 * 720.0) / (0.325 * 1280.0)
            cx = float(np.clip(c_xy[0], -2 + span_x * 0.4, p2.pitch_length_m + 2 - span_x * 0.4))
            cy = float(np.clip(c_xy[1], -2 + span_y * 0.4, p2.pitch_width_m + 2 - span_y * 0.4))
            ax_zoom.set_xlim(cx - span_x / 2.0, cx + span_x / 2.0)
            ax_zoom.set_ylim(cy + span_y / 2.0, cy - span_y / 2.0)
            ax_zoom.set_title("Zoomed Target & Uncertainty Context", color="#f8fafc", fontsize=9.8, fontweight="bold", pad=5)

            # 3. Live error timeline panel
            ax_err.set_facecolor("#1e293b")
            for sp in ax_err.spines.values():
                sp.set_color("#475569")
            ax_err.axvspan(spec["off_start"], spec["off_end"], color="#ef4444", alpha=0.14, label="Off-screen episode")
            ax_err.plot(ts_seq[: k_i + 1], err_b2[: k_i + 1], color=PALETTE["b2"], lw=2.0, label="B2 Err (m)")
            ax_err.plot(ts_seq[: k_i + 1], err_b5[: k_i + 1], color=PALETTE["b5"], lw=2.2, label="B5 W4 Err (m)")
            if spec["show_ema"]:
                ax_err.plot(ts_seq[: k_i + 1], err_em[: k_i + 1], color=PALETTE["b5_ema"], lw=1.6, ls="--", label="EMA-60s (W4.1)")
            ax_err.axvline(ts, color="#facc15", lw=1.2, ls=":")
            ax_err.set_xlim(spec["t_start"], spec["t_end"])
            ax_err.set_ylim(0.0, ymax_err)
            ax_err.set_xlabel("Period 2 Time (s)", color="#cbd5e1", fontsize=8.4)
            ax_err.set_ylabel("Error vs Eval GT (m)", color="#cbd5e1", fontsize=8.4)
            ax_err.tick_params(colors="#cbd5e1", labelsize=7.8)
            ax_err.grid(color="#334155", alpha=0.5, lw=0.6)
            cur_e2 = f"{err_b2[k_i]:.1f}m" if np.isfinite(err_b2[k_i]) else "vis"
            cur_e5 = f"{err_b5[k_i]:.1f}m" if np.isfinite(err_b5[k_i]) else "vis"
            ax_err.set_title(f"Live Error (Eval-Only GT) | B2={cur_e2}  B5={cur_e5}", color="#f8fafc", fontsize=9.2, fontweight="bold", pad=4)
            ax_err.legend(loc="upper left", fontsize=7.2, facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc")

            # Bottom story footnote
            fig.text(0.5, 0.012, spec["story_note"], color="#cbd5e1", fontsize=8.4, ha="center", va="bottom")

            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            if buf.shape[0] != height_px or buf.shape[1] != width_px:
                raise RuntimeError(f"Unexpected rendered frame shape {buf.shape}, expected ({height_px}, {width_px}, 3)")
            proc.stdin.write(buf.tobytes())
            if k_i == poster_k:
                fig.savefig(poster_path, dpi=100, facecolor="#0f172a")
    finally:
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        plt.close(fig)
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (rc={ret}) for {mp4_path.name}: {stderr_out[-400:]}")

    # Generate compact 640x360 palette-optimized GIF preview directly from the MP4
    gif_cmd = [
        ffmpeg_bin, "-y",
        "-i", str(mp4_path),
        "-vf", "fps=5,scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
        str(gif_path),
    ]
    g_res = subprocess.run(gif_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if g_res.returncode != 0:
        raise RuntimeError(f"ffmpeg GIF preview failed for {gif_path.name}: {g_res.stderr[-300:]}")

    dur_s = round(len(idxs) / float(fps), 2)
    return {
        "id": spec["id"],
        "title": spec["title"],
        "mp4": f"videos/{mp4_path.name}",
        "gif": f"videos/{gif_path.name}",
        "poster": f"videos/{poster_path.name}",
        "width": width_px,
        "height": height_px,
        "fps": fps,
        "n_frames": int(len(idxs)),
        "duration_s": dur_s,
        "duration_label": f"{dur_s:.1f} s, 1280×720, {fps} fps (1.0× real-time)",
        "source_files": ["week4_benchmark_results.json", "cache_5hz/DFL-MAT-J03WMX P2"],
        "dataset": f"DFL-MAT-J03WMX Period 2 ({spec['t_start']:.1f}–{spec['t_end']:.1f} s, target {spec['tag']})",
        "method": "B2_windowed_damped_cv vs B5_team_shape_context (W4 ref)" + (" + B5_ema_60s (W4.1)" if spec["show_ema"] else ""),
        "camera_policy": replay["policy_id"],
        "split": "DFL-MAT-J03WMX held-out tracking sequence",
        "shows_ground_truth": True,
        "synthetic_camera_or_dropout": True,
        "caption": spec["story_note"] + " Yellow star/dotted trail = evaluation-only ground truth (unavailable to estimators). Tracking-based simulated-camera replay (not real broadcast video).",
    }


def generate_all_animations(
    replay: dict[str, Any],
    out_vid_dir: Path,
    *,
    frame_stride: int = 1,
) -> list[dict[str, Any]]:
    """Render all 4 showcase MP4 animations and GIF previews."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH; cannot encode showcase MP4/GIF files")
    entries = []
    for spec in ANIMATION_SPECS:
        print(f"[Showcase] Rendering {spec['stem']}.mp4 + .gif ...", flush=True)
        entries.append(_render_single_animation(replay, spec, out_vid_dir, ffmpeg_bin, fps=5, frame_stride=frame_stride))
    return entries
