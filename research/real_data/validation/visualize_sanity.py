"""Generate visual sanity-check plots from normalized DFL and Metrica tracking files."""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loaders.common_schema import TRACKING_FIELDS


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _draw_canonical_pitch(ax, pitch_l: float = 105.0, pitch_w: float = 68.0) -> None:
    """Draw a canonical top-left-origin pitch (y=0 top touchline, y=68 bottom touchline)."""
    ax.set_facecolor("#1e4d2b")
    lw = 1.2
    lc = "white"
    ax.add_patch(patches.Rectangle((0, 0), pitch_l, pitch_w, fill=False, edgecolor=lc, lw=lw))
    ax.plot([pitch_l / 2, pitch_l / 2], [0, pitch_w], color=lc, lw=lw)
    ax.add_patch(patches.Circle((pitch_l / 2, pitch_w / 2), 9.15, fill=False, edgecolor=lc, lw=lw))
    # Penalty boxes (16.5m x 40.32m)
    ax.add_patch(patches.Rectangle((0, (pitch_w - 40.32) / 2), 16.5, 40.32, fill=False, edgecolor=lc, lw=lw))
    ax.add_patch(patches.Rectangle((pitch_l - 16.5, (pitch_w - 40.32) / 2), 16.5, 40.32, fill=False, edgecolor=lc, lw=lw))
    ax.set_xlim(-3, pitch_l + 3)
    # Invert y so y=0 is at the top of the plot (canonical top-left display)
    ax.set_ylim(pitch_w + 3, -3)
    ax.set_aspect("equal")
    ax.set_xlabel("x_m (0 = left goal line, 105 = right goal line)")
    ax.set_ylabel("y_m (0 = top touchline, 68 = bottom touchline)")


def _load_frame_snapshot(tracking_path: Path, target_frame: int) -> list[dict[str, str]]:
    i_fid = TRACKING_FIELDS.index("frame_id")
    i_obs = TRACKING_FIELDS.index("is_observed")
    target_str = str(target_frame)
    rows = []
    with _open_text(tracking_path) as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if row[i_fid] == target_str and row[i_obs] == "true":
                rows.append(dict(zip(TRACKING_FIELDS, row)))
    return rows


def _load_trajectory_window(tracking_path: Path, start_frame: int, end_frame: int) -> dict[str, list[tuple[int, float, float, str, str, str]]]:
    i_fid = TRACKING_FIELDS.index("frame_id")
    i_eid = TRACKING_FIELDS.index("entity_id")
    i_et = TRACKING_FIELDS.index("entity_type")
    i_tid = TRACKING_FIELDS.index("team_id")
    i_role = TRACKING_FIELDS.index("role")
    i_xm = TRACKING_FIELDS.index("x_m")
    i_ym = TRACKING_FIELDS.index("y_m")
    i_obs = TRACKING_FIELDS.index("is_observed")

    trajs: dict[str, list[tuple[int, float, float, str, str, str]]] = {}
    with _open_text(tracking_path) as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if row[i_obs] != "true":
                continue
            fid = int(row[i_fid])
            if start_frame <= fid <= end_frame:
                trajs.setdefault(row[i_eid], []).append(
                    (fid, float(row[i_xm]), float(row[i_ym]), row[i_et], row[i_tid], row[i_role])
                )
    for v in trajs.values():
        v.sort(key=lambda t: t[0])
    return trajs


def plot_snapshot(tracking_path: Path, target_frame: int, title: str, out_png: Path) -> dict[str, object]:
    rows = _load_frame_snapshot(tracking_path, target_frame)
    if not rows:
        raise ValueError(f"No observed rows found for frame {target_frame} in {tracking_path}")

    teams = sorted({r["team_id"] for r in rows if r["team_id"]})
    team_colors = {}
    palette = ["#38bdf8", "#f43f5e", "#a855f7"]
    for idx, t in enumerate(teams):
        team_colors[t] = palette[idx % len(palette)]

    fig, ax = plt.subplots(figsize=(11, 7.2))
    _draw_canonical_pitch(ax, float(rows[0]["pitch_length_m"]), float(rows[0]["pitch_width_m"]))

    for r in rows:
        x, y = float(r["x_m"]), float(r["y_m"])
        et = r["entity_type"]
        if et == "ball":
            ax.scatter([x], [y], s=95, c="#facc15", edgecolors="black", linewidths=1.3, zorder=6, label="Ball")
        elif et == "referee":
            ax.scatter([x], [y], s=55, c="#94a3b8", marker="^", edgecolors="black", linewidths=0.7, zorder=4)
        else:
            c = team_colors.get(r["team_id"], "#ffffff")
            marker = "s" if et == "goalkeeper" else "o"
            ax.scatter([x], [y], s=85, c=c, marker=marker, edgecolors="white", linewidths=0.9, zorder=5)
            lbl = r["role"] or r["jersey_number"] or ""
            if lbl:
                ax.text(x, y - 1.3, lbl, color="white", fontsize=6.5, ha="center", va="bottom", zorder=7)

    # Deduplicated legend
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=team_colors[t], markersize=8, linestyle="None", label=t.split(":")[-1])
        for t in teams
    ]
    handles.append(plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#64748b", markersize=8, linestyle="None", label="Goalkeeper (square)"))
    handles.append(plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#94a3b8", markersize=8, linestyle="None", label="Referee"))
    handles.append(plt.Line2D([0], [0], marker="o", color="black", markerfacecolor="#facc15", markersize=8, linestyle="None", label="Ball"))
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.85)
    ax.set_title(f"{title} | frame={target_frame} | t={rows[0]['timestamp_s']}s | observed={len(rows)}", fontsize=11, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return {"plot": str(out_png), "frame_id": target_frame, "observed_entities": len(rows), "teams": teams}


def plot_trajectories(tracking_path: Path, start_frame: int, end_frame: int, title: str, out_png: Path) -> dict[str, object]:
    trajs = _load_trajectory_window(tracking_path, start_frame, end_frame)
    fig, ax = plt.subplots(figsize=(11, 7.2))
    _draw_canonical_pitch(ax)

    # Plot ball + up to 4 most active outfield players
    ball_items = [(eid, pts) for eid, pts in trajs.items() if pts[0][3] == "ball"]
    player_items = [(eid, pts) for eid, pts in trajs.items() if pts[0][3] == "player"]
    player_items.sort(key=lambda kv: sum(abs(b[1] - a[1]) + abs(b[2] - a[2]) for a, b in zip(kv[1], kv[1][1:])), reverse=True)

    colors = ["#38bdf8", "#f43f5e", "#4ade80", "#fb923c"]
    plotted = []
    for idx, (eid, pts) in enumerate(player_items[:4]):
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        c = colors[idx % len(colors)]
        lbl = f"{eid.split(':')[-1]} ({pts[0][5] or 'player'})"
        ax.plot(xs, ys, color=c, lw=1.8, alpha=0.9, label=lbl)
        ax.scatter([xs[0]], [ys[0]], color=c, marker="o", s=45, edgecolors="white", zorder=5)
        ax.scatter([xs[-1]], [ys[-1]], color=c, marker="X", s=65, edgecolors="black", zorder=6)
        plotted.append(eid)

    for eid, pts in ball_items[:1]:
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        ax.plot(xs, ys, color="#facc15", lw=2.2, linestyle="--", alpha=0.95, label="Ball", zorder=7)
        ax.scatter([xs[0], xs[-1]], [ys[0], ys[-1]], color="#facc15", edgecolors="black", s=55, zorder=8)

    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    ax.set_title(f"{title} | frames {start_frame}–{end_frame} ({(end_frame - start_frame)/25.0:.1f}s)", fontsize=11, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return {"plot": str(out_png), "start_frame": start_frame, "end_frame": end_frame, "players_plotted": plotted}


def main() -> None:
    p = argparse.ArgumentParser(description="Generate visual sanity-check plots from normalized data.")
    p.add_argument("--normalized-root", default="data/external/normalized")
    p.add_argument("--out-dir", default="data/external/normalized/verification")
    a = p.parse_args()

    norm = Path(a.normalized_root)
    out = Path(a.out_dir)

    results = []
    dfl_p1 = norm / "dfl_idsse/DFL-MAT-J03WMX/tracking_p1.csv.gz"
    if dfl_p1.exists():
        results.append(plot_snapshot(dfl_p1, 10529, "DFL J03WMX (Köln vs Bayern, 1st Half)", out / "sanity_dfl_j03wmx_snapshot.png"))
        results.append(plot_trajectories(dfl_p1, 10500, 11000, "DFL J03WMX Trajectories (20 s)", out / "sanity_dfl_j03wmx_trajectories.png"))

    m1_p1 = norm / "metrica/Sample_Game_1/tracking_p1.csv.gz"
    if m1_p1.exists():
        results.append(plot_snapshot(m1_p1, 500, "Metrica Sample_Game_1 (Standard CSV, 1st Half)", out / "sanity_metrica_g1_snapshot.png"))
        results.append(plot_trajectories(m1_p1, 1, 500, "Metrica Sample_Game_1 Trajectories (20 s)", out / "sanity_metrica_g1_trajectories.png"))

    m3_p1 = norm / "metrica/Sample_Game_3/tracking_p1.csv.gz"
    if m3_p1.exists():
        results.append(plot_snapshot(m3_p1, 361, "Metrica Sample_Game_3 (FIFA/EPTS, 1st Half Kickoff)", out / "sanity_metrica_g3_snapshot.png"))

    for r in results:
        print("[VisualSanity]", r, flush=True)


if __name__ == "__main__":
    main()
