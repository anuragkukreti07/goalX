"""Reusable publication-grade pitch rendering, scientific plot styling, and offline HTML gallery helpers.

Designed as the permanent visual layer for GoalX weekly showcases (see `docs/EXPERIMENT_OUTPUT_STANDARD.md`).
"""

from __future__ import annotations

from html import escape
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


# Colorblind-safe, high-contrast scientific palette used consistently across all GoalX figures & videos
PALETTE: dict[str, str] = {
    "b1": "#64748b",          # slate
    "b2": "#ea580c",          # vivid orange (kinematic reference)
    "b3": "#0284c7",          # cerulean blue
    "b4": "#9333ea",          # purple (oracle ablation)
    "b5": "#059669",          # emerald green (Week 4 primary B5_team)
    "b5_ema": "#0d9488",      # teal (Week 4.1 EMA_60s)
    "b5_corr": "#2563eb",     # royal blue (Week 4.1 corr_inflated)
    "b5_ci": "#d97706",       # amber (Week 4.1 Fast CI)
    "nc_id": "#6366f1",       # indigo (in-frame ID swap)
    "nc_shuf": "#94a3b8",     # light slate (shuffled control)
    "gt": "#facc15",          # gold/yellow star (evaluation-only GT)
    "gt_dark": "#dc2626",     # crimson on light backgrounds
    "fov_fill": "#fef08a",    # soft yellow frustum fill
    "fov_edge": "#eab308",    # gold frustum border
    "team_target": "#38bdf8", # cyan/sky blue for target's team
    "team_opp": "#f43f5e",    # rose/red for opponent team
    "ball": "#ffffff",
    "miss": "#fb923c",
    "bg_dark": "#0f172a",
    "panel_dark": "#1e293b",
    "text_light": "#f8fafc",
    "grid": "#cbd5e1",
}


def apply_scientific_style() -> None:
    """Configure clean, publication-ready Matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cbd5e1",
            "savefig.facecolor": "#ffffff",
            "svg.fonttype": "none",
        }
    )


def draw_football_pitch(
    ax: plt.Axes,
    pitch_l: float = 105.0,
    pitch_w: float = 68.0,
    *,
    margin_x: float = 4.5,
    margin_y: float = 4.0,
    dark_mode: bool = False,
    show_axes_labels: bool = True,
) -> None:
    """Render a FIFA-proportioned football pitch in canonical GoalX coordinates ([0, L] x [0, W], y down)."""
    turf_a = "#174b2a" if dark_mode else "#1b5e35"
    turf_b = "#1b5631" if dark_mode else "#1f6a3c"
    outer_bg = "#0f2e1c" if dark_mode else "#134225"
    lc = "#e2e8f0" if dark_mode else "#ffffff"

    ax.set_facecolor(outer_bg)
    # Subtle mowed grass stripes inside [0, pitch_l] x [0, pitch_w]
    n_stripes = 12
    sw = pitch_l / n_stripes
    for k in range(n_stripes):
        ax.add_patch(
            patches.Rectangle(
                (k * sw, 0.0), sw, pitch_w,
                facecolor=turf_a if (k % 2 == 0) else turf_b,
                edgecolor="none",
                zorder=0,
            )
        )

    # Outer boundary & halfway line
    ax.add_patch(patches.Rectangle((0.0, 0.0), pitch_l, pitch_w, fill=False, edgecolor=lc, lw=1.4, zorder=1))
    ax.plot([pitch_l / 2.0, pitch_l / 2.0], [0.0, pitch_w], color=lc, lw=1.1, zorder=1)
    # Center circle & center spot
    ax.add_patch(patches.Circle((pitch_l / 2.0, pitch_w / 2.0), 9.15, fill=False, edgecolor=lc, lw=1.1, zorder=1))
    ax.add_patch(patches.Circle((pitch_l / 2.0, pitch_w / 2.0), 0.4, facecolor=lc, edgecolor="none", zorder=1))

    # Penalty areas (16.5 m x 40.32 m) and 6-yard boxes (5.5 m x 18.32 m)
    pa_y0 = (pitch_w - 40.32) / 2.0
    ga_y0 = (pitch_w - 18.32) / 2.0
    goal_y0 = (pitch_w - 7.32) / 2.0
    for left in (True, False):
        x_pa = 0.0 if left else pitch_l - 16.5
        x_ga = 0.0 if left else pitch_l - 5.5
        x_pen = 11.0 if left else pitch_l - 11.0
        x_goal = -2.2 if left else pitch_l
        ax.add_patch(patches.Rectangle((x_pa, pa_y0), 16.5, 40.32, fill=False, edgecolor=lc, lw=1.1, zorder=1))
        ax.add_patch(patches.Rectangle((x_ga, ga_y0), 5.5, 18.32, fill=False, edgecolor=lc, lw=1.0, zorder=1))
        ax.add_patch(patches.Rectangle((x_goal, goal_y0), 2.2, 7.32, fill=False, edgecolor=lc, lw=1.3, zorder=1))
        ax.add_patch(patches.Circle((x_pen, pitch_w / 2.0), 0.35, facecolor=lc, edgecolor="none", zorder=1))
        # Penalty arc (9.15 m from penalty spot outside the 16.5 m line)
        half_ang = math.degrees(math.acos(5.5 / 9.15))
        t1, t2 = (-half_ang, half_ang) if left else (180.0 - half_ang, 180.0 + half_ang)
        ax.add_patch(
            patches.Arc((x_pen, pitch_w / 2.0), 18.3, 18.3, angle=0.0, theta1=t1, theta2=t2, edgecolor=lc, lw=1.0, zorder=1)
        )

    ax.set_xlim(-margin_x, pitch_l + margin_x)
    ax.set_ylim(pitch_w + margin_y, -margin_y)  # canonical GoalX y increases downward
    ax.set_aspect("equal")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#475569" if dark_mode else "#334155")
    if show_axes_labels:
        tc = "#cbd5e1" if dark_mode else "#334155"
        ax.set_xlabel("Pitch Length x (m)", color=tc, fontsize=9)
        ax.set_ylabel("Pitch Width y (m)", color=tc, fontsize=9)
        ax.tick_params(colors=tc, labelsize=8)
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def draw_gaussian_hdr(
    ax: plt.Axes,
    mean_xy: np.ndarray,
    cov_xy: np.ndarray,
    *,
    chi2_val: float = 4.60517,
    edgecolor: str = "#059669",
    facecolor: str | None = None,
    alpha: float = 0.16,
    lw: float = 1.8,
    ls: str = "-",
    zorder: int = 4,
    label: str | None = None,
) -> None:
    """Draw a 2D Gaussian highest-density ellipse (default chi2=4.6052 -> 90% HDR; 1.3863 -> 50% HDR)."""
    sym = 0.5 * (cov_xy + cov_xy.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, 1e-6)
    angle = math.degrees(math.atan2(float(vecs[1, 1]), float(vecs[0, 1])))
    width = 2.0 * math.sqrt(chi2_val * float(vals[1]))
    height = 2.0 * math.sqrt(chi2_val * float(vals[0]))
    if facecolor is not None:
        ax.add_patch(
            patches.Ellipse(
                xy=(float(mean_xy[0]), float(mean_xy[1])),
                width=width,
                height=height,
                angle=angle,
                facecolor=facecolor,
                edgecolor="none",
                alpha=alpha,
                zorder=zorder,
            )
        )
    ax.add_patch(
        patches.Ellipse(
            xy=(float(mean_xy[0]), float(mean_xy[1])),
            width=width,
            height=height,
            angle=angle,
            fill=False,
            edgecolor=edgecolor,
            lw=lw,
            linestyle=ls,
            zorder=zorder + 0.1,
            label=label,
        )
    )


def save_figure_pair(fig: plt.Figure, out_dir: Path, stem: str, *, dpi: int = 200) -> dict[str, str]:
    """Save figure as both high-DPI PNG and vector SVG, then close cleanly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return {"png": f"images/{png_path.name}", "svg": f"images/{svg_path.name}"}


def render_offline_gallery_html(
    *,
    title: str,
    subtitle: str,
    commit_sha: str,
    generated_at: str,
    summary_cards: list[dict[str, str]],
    overview_bullets: list[str],
    caveat_banner: str,
    sections: list[dict[str, Any]],
    report_links: list[dict[str, str]],
    repro_commands: list[str],
    overview_heading: str = "Research Overview",
) -> str:
    """Render a completely self-contained offline HTML showcase gallery (zero external CDNs)."""
    cards_html = "\n".join(
        f"""<div class="kpi-card">
          <div class="kpi-label">{escape(c['label'])}</div>
          <div class="kpi-value">{escape(c['value'])}</div>
          <div class="kpi-sub">{escape(c['sub'])}</div>
        </div>"""
        for c in summary_cards
    )
    bullets_html = "\n".join(f"<li>{b}</li>" for b in overview_bullets)
    nav_html = "\n".join(
        f'<a href="#{escape(sec["id"])}">{escape(sec["nav_label"])}</a>' for sec in sections
    )

    sec_blocks: list[str] = []
    for sec in sections:
        items_html: list[str] = []
        for item in sec["items"]:
            badges = " ".join(
                f'<span class="badge badge-{escape(b["kind"])}">{escape(b["text"])}</span>'
                for b in item.get("badges", [])
            )
            if item["kind"] == "figure":
                media = f"""
                <div class="media-wrap">
                  <a href="{escape(item['png'])}" target="_blank" title="Open full-resolution PNG">
                    <img src="{escape(item['png'])}" alt="{escape(item['title'])}" loading="lazy" />
                  </a>
                </div>
                <div class="asset-links">
                  <a href="{escape(item['png'])}" target="_blank">Open PNG</a>
                  <a href="{escape(item['svg'])}" target="_blank">Open SVG (Vector)</a>
                </div>"""
            else:
                gif_html = ""
                if item.get("gif"):
                    gif_html = f"""
                    <details class="gif-preview">
                      <summary>Show lightweight GIF preview (fallback if video codec is unavailable)</summary>
                      <img src="{escape(item['gif'])}" alt="{escape(item['title'])} GIF preview" loading="lazy" />
                    </details>"""
                media = f"""
                <div class="media-wrap video-wrap">
                  <video controls preload="metadata" playsinline poster="{escape(item.get('poster', ''))}">
                    <source src="{escape(item['mp4'])}" type="video/mp4" />
                    Your browser does not support HTML5 MP4 video. Open the GIF preview below.
                  </video>
                </div>
                <div class="asset-links">
                  <a href="{escape(item['mp4'])}" target="_blank">Open MP4 ({escape(item.get('duration_label', ''))})</a>
                  {f'<a href="{escape(item["gif"])}" target="_blank">Open GIF Preview</a>' if item.get("gif") else ''}
                </div>
                {gif_html}"""

            prov_html = escape(item.get("provenance_note", ""))
            items_html.append(
                f"""<article class="card {'card-wide' if item.get('wide') else ''}">
                  <div class="card-header">
                    <h3>{escape(item['title'])}</h3>
                    <div class="badges">{badges}</div>
                  </div>
                  {media}
                  <p class="caption">{escape(item['caption'])}</p>
                  <div class="provenance"><strong>Provenance:</strong> {prov_html}</div>
                </article>"""
            )
        sec_blocks.append(
            f"""<section id="{escape(sec['id'])}" class="section">
              <div class="section-head">
                <h2>{escape(sec['title'])}</h2>
                <p>{escape(sec['intro'])}</p>
              </div>
              <div class="grid {'grid-single' if sec.get('single_col') else ''}">
                {''.join(items_html)}
              </div>
            </section>"""
        )

    reports_html = "\n".join(
        f'<li><code>{escape(r["path"])}</code> — {escape(r["desc"])}</li>' for r in report_links
    )
    repro_html = escape("\n".join(repro_commands))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{escape(title)}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --accent: #059669;
    --accent-2: #ea580c;
    --navy: #0f172a;
    --warn-bg: #fffbeb;
    --warn-border: #f59e0b;
    --warn-ink: #78350f;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
  }}
  header.hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #134e4a 100%);
    color: #f8fafc;
    padding: 2.6rem 1.5rem 2.2rem;
    border-bottom: 4px solid var(--accent);
  }}
  .container {{ max-width: 1360px; margin: 0 auto; padding: 0 1.25rem; }}
  .hero h1 {{ margin: 0 0 0.4rem; font-size: 2.05rem; letter-spacing: -0.02em; }}
  .hero .subtitle {{ color: #cbd5e1; font-size: 1.05rem; max-width: 960px; margin: 0 0 1rem; }}
  .meta-row {{ display: flex; flex-wrap: wrap; gap: 0.75rem; font-size: 0.84rem; color: #94a3b8; }}
  .meta-row code {{ background: rgba(255,255,255,0.1); color: #e2e8f0; padding: 0.12rem 0.45rem; border-radius: 4px; }}
  nav.toc {{
    position: sticky; top: 0; z-index: 30;
    background: rgba(255,255,255,0.96);
    border-bottom: 1px solid var(--border);
    backdrop-filter: blur(6px);
  }}
  nav.toc .inner {{
    max-width: 1360px; margin: 0 auto; padding: 0.65rem 1.25rem;
    display: flex; flex-wrap: wrap; gap: 0.5rem 1rem; align-items: center;
  }}
  nav.toc a {{
    text-decoration: none; color: #334155; font-size: 0.88rem; font-weight: 600;
    padding: 0.25rem 0.55rem; border-radius: 6px;
  }}
  nav.toc a:hover {{ background: #ecfdf5; color: #047857; }}
  .caveat {{
    margin: 1.4rem 0; padding: 1rem 1.2rem;
    background: var(--warn-bg); border-left: 4px solid var(--warn-border);
    border-radius: 6px; color: var(--warn-ink); font-size: 0.93rem;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 1rem; margin: 1.4rem 0 1.8rem;
  }}
  .kpi-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 1rem 1.15rem; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }}
  .kpi-label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 700; }}
  .kpi-value {{ font-size: 1.5rem; font-weight: 800; color: var(--navy); margin: 0.2rem 0; }}
  .kpi-sub {{ font-size: 0.83rem; color: var(--muted); }}
  .overview-box {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 1.25rem 1.5rem; margin-bottom: 2rem;
  }}
  .overview-box h2 {{ margin-top: 0; font-size: 1.25rem; }}
  .overview-box ul {{ margin: 0.4rem 0 0; padding-left: 1.25rem; }}
  .overview-box li {{ margin-bottom: 0.45rem; }}
  .section {{ margin: 2.4rem 0; scroll-margin-top: 3.6rem; }}
  .section-head {{ margin-bottom: 1rem; border-bottom: 2px solid var(--border); padding-bottom: 0.45rem; }}
  .section-head h2 {{ margin: 0 0 0.25rem; font-size: 1.4rem; color: var(--navy); }}
  .section-head p {{ margin: 0; color: var(--muted); font-size: 0.95rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 1.35rem; }}
  .grid-single {{ grid-template-columns: 1fr; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 1.1rem 1.2rem; box-shadow: 0 2px 6px rgba(15,23,42,0.05);
    display: flex; flex-direction: column; gap: 0.75rem;
  }}
  .card-wide {{ grid-column: 1 / -1; }}
  .card-header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 0.5rem; }}
  .card-header h3 {{ margin: 0; font-size: 1.08rem; color: var(--navy); }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 0.35rem; }}
  .badge {{
    font-size: 0.72rem; font-weight: 700; padding: 0.16rem 0.5rem; border-radius: 999px;
    letter-spacing: 0.02em; text-transform: uppercase;
  }}
  .badge-bench {{ background: #dcfce7; color: #166534; }}
  .badge-audit {{ background: #dbeafe; color: #1e40af; }}
  .badge-sim {{ background: #fef3c7; color: #92400e; }}
  .badge-gt {{ background: #fee2e2; color: #991b1b; }}
  .media-wrap {{
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden;
    display: flex; align-items: center; justify-content: center;
  }}
  .media-wrap img {{ width: 100%; height: auto; display: block; }}
  .video-wrap {{ background: #0f172a; }}
  .video-wrap video {{ width: 100%; max-height: 640px; display: block; }}
  .asset-links {{ display: flex; flex-wrap: wrap; gap: 0.85rem; font-size: 0.85rem; }}
  .asset-links a {{ color: #047857; font-weight: 600; text-decoration: none; }}
  .asset-links a:hover {{ text-decoration: underline; }}
  .gif-preview {{ font-size: 0.85rem; color: var(--muted); }}
  .gif-preview summary {{ cursor: pointer; font-weight: 600; color: #334155; }}
  .gif-preview img {{ width: 100%; max-width: 720px; margin-top: 0.6rem; border-radius: 6px; border: 1px solid var(--border); }}
  .caption {{ margin: 0; font-size: 0.92rem; color: #1e293b; }}
  .provenance {{
    font-size: 0.8rem; color: var(--muted); background: #f8fafc;
    border: 1px solid #e2e8f0; border-radius: 6px; padding: 0.55rem 0.75rem;
  }}
  pre.code-block {{
    background: #0f172a; color: #e2e8f0; padding: 1rem 1.2rem; border-radius: 8px;
    overflow-x: auto; font-size: 0.84rem; line-height: 1.5;
  }}
  footer {{
    margin-top: 3rem; padding: 1.6rem 1.25rem; background: #0f172a; color: #94a3b8; font-size: 0.85rem;
  }}
  @media (max-width: 680px) {{
    .grid {{ grid-template-columns: 1fr; }}
    .hero h1 {{ font-size: 1.55rem; }}
  }}
</style>
</head>
<body>
<header class="hero">
  <div class="container">
    <h1>{escape(title)}</h1>
    <p class="subtitle">{escape(subtitle)}</p>
    <div class="meta-row">
      <span>Branch: <code>feat/offscreen-research</code></span>
      <span>Source Commit: <code>{escape(commit_sha)}</code></span>
      <span>Generated: <code>{escape(generated_at)}</code></span>
      <span>Offline Self-Contained Gallery (Zero CDN)</span>
    </div>
  </div>
</header>

<nav class="toc">
  <div class="inner">
    {nav_html}
    <a href="#reproducibility">Reports &amp; Reproducibility</a>
  </div>
</nav>

<main class="container">
  <div class="caveat"><strong>Scientific &amp; Simulation Notice:</strong> {escape(caveat_banner)}</div>

  <div class="kpi-grid">{cards_html}</div>

  <div class="overview-box">
    <h2>{escape(overview_heading)}</h2>
    <ul>{bullets_html}</ul>
  </div>

  {''.join(sec_blocks)}

  <section id="reproducibility" class="section">
    <div class="section-head">
      <h2>Underlying Reports, Provenance &amp; Regeneration</h2>
      <p>Every figure and video in this showcase is generated directly from validated benchmark/audit JSON outputs and normalized 5 Hz tracking caches (see <code>manifest.json</code>).</p>
    </div>
    <div class="overview-box">
      <h3>Authoritative Research Reports &amp; Outputs</h3>
      <ul>{reports_html}</ul>
      <h3>Exact Showcase Regeneration Commands</h3>
      <pre class="code-block">{repro_html}</pre>
    </div>
  </section>
</main>

<footer>
  <div class="container">
    GoalX Visual Research Showcase &mdash; Generated programmatically from verified DFL/IDSSE (7 matches) and Metrica Sports (3 matches) tracking benchmarks. All hidden ground-truth overlays in animations and pitch diagrams are strictly evaluation-only.
  </div>
</footer>
</body>
</html>
"""
