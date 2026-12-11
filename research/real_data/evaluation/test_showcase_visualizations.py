"""Automated validation & smoke tests for the GoalX Through-Week-4 Visual Research Showcase.

Validates:
1. Reusable pitch/theme/HTML utilities (`pitch_theme.py`) on synthetic inputs (runs in CI without data).
2. All generated through-Week-4 PNG/SVG figures exist, are non-empty, and have valid dimensions.
3. All generated MP4/GIF animations (when present locally) open & decode cleanly via OpenCV/Pillow at 1280x720.
4. `index.html` is strictly offline (zero external CDN URLs) and references every artifact in `manifest.json`.
5. `manifest.json` records full required provenance fields and every referenced asset exists.
6. Local ZIP archive (when present) opens cleanly and contains `index.html`, `manifest.json`, `README.md`, images, and videos.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import zipfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from visualisation.pitch_theme import (
    apply_scientific_style,
    draw_football_pitch,
    draw_gaussian_hdr,
    render_offline_gallery_html,
    save_figure_pair,
)

SHOWCASE_DIR = REPO_ROOT / "reports" / "visualizations" / "through-week4"
ZIP_PATH = REPO_ROOT / "reports" / "visualizations" / "GoalX_Visual_Progress_Through_Week4.zip"


def test_reusable_pitch_theme_and_offline_html_smoke(tmp_path: Path):
    """Reusable pitch renderer, PNG/SVG saver, and offline HTML builder must work cleanly on synthetic data."""
    apply_scientific_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    draw_football_pitch(ax, 105.0, 68.0, dark_mode=True)
    draw_gaussian_hdr(ax, np.array([40.0, 34.0]), np.diag([16.0, 9.0]), edgecolor="#059669", facecolor="#059669")
    out_paths = save_figure_pair(fig, tmp_path / "images", "smoke_pitch", dpi=100)

    png_p = tmp_path / out_paths["png"]
    svg_p = tmp_path / out_paths["svg"]
    assert png_p.exists() and png_p.stat().st_size > 1000
    assert svg_p.exists() and "<svg" in svg_p.read_text(encoding="utf-8")[:500]
    with Image.open(png_p) as im:
        assert im.width >= 500 and im.height >= 300

    html = render_offline_gallery_html(
        title="Smoke Gallery",
        subtitle="Test",
        commit_sha="0000000",
        generated_at="2026-01-01",
        summary_cards=[{"label": "KPI", "value": "1.0", "sub": "sub"}],
        overview_bullets=["Bullet 1"],
        caveat_banner="Simulated test.",
        sections=[
            {
                "id": "sec1",
                "nav_label": "Sec 1",
                "title": "Section 1",
                "intro": "Intro",
                "items": [
                    {
                        "kind": "figure",
                        "title": "Smoke Fig",
                        "png": out_paths["png"],
                        "svg": out_paths["svg"],
                        "caption": "Test caption",
                        "badges": [{"kind": "bench", "text": "Test"}],
                        "provenance_note": "Synthetic",
                    }
                ],
            }
        ],
        report_links=[{"path": "docs/EXPERIMENT_OUTPUT_STANDARD.md", "desc": "Standard"}],
        repro_commands=["echo ok"],
    )
    assert "Smoke Gallery" in html
    assert out_paths["png"] in html
    assert out_paths["svg"] in html
    assert not re.search(r'(?:src|href)=["\']https?://', html, flags=re.IGNORECASE)


def test_through_week4_manifest_html_and_static_images_integrity():
    """Verify manifest.json provenance, offline index.html references, and all 10 PNG+SVG figures."""
    manifest_path = SHOWCASE_DIR / "manifest.json"
    index_path = SHOWCASE_DIR / "index.html"
    readme_path = SHOWCASE_DIR / "README.md"
    assert manifest_path.exists(), f"Missing {manifest_path}"
    assert index_path.exists(), f"Missing {index_path}"
    assert readme_path.exists(), f"Missing {readme_path}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    html = index_path.read_text(encoding="utf-8")

    # Strictly offline HTML: zero external http/https src or href references
    assert not re.search(r'(?:src|href)=["\']https?://', html, flags=re.IGNORECASE)

    assert manifest["counts"]["png_figures"] == 10
    assert manifest["counts"]["svg_figures"] == 10

    required_keys = {
        "id", "kind", "output_filename", "description", "source_files", "dataset",
        "method", "camera_policy", "evaluation_split", "commit_sha",
        "shows_ground_truth", "contains_synthetic_camera_or_dropout", "generation_command",
    }
    png_count = 0
    svg_count = 0
    for art in manifest["artifacts"]:
        assert required_keys.issubset(art.keys()), f"Missing provenance keys in {art.get('id')}"
        rel = art["output_filename"]
        full = SHOWCASE_DIR / rel
        if art["kind"] in ("figure_png", "figure_svg"):
            assert full.exists() and full.stat().st_size > 1000, f"Invalid static figure: {full}"
            assert rel in html, f"Figure {rel} is not referenced in index.html"
            if art["kind"] == "figure_png":
                png_count += 1
                with Image.open(full) as im:
                    assert im.width >= 1000 and im.height >= 600, f"Low-res PNG {rel}: {im.size}"
            else:
                svg_count += 1
                assert "<svg" in full.read_text(encoding="utf-8")[:600]
        elif art["kind"] in ("animation_mp4", "animation_gif", "animation_poster"):
            assert rel in html, f"Animation asset {rel} is not referenced in index.html"

    assert png_count == 10
    assert svg_count == 10


def test_through_week4_local_videos_gifs_and_zip_decodable():
    """Verify local MP4 videos decode cleanly at 1280x720, GIFs open via Pillow, and ZIP is complete."""
    vid_dir = SHOWCASE_DIR / "videos"
    mp4s = sorted(vid_dir.glob("*.mp4")) if vid_dir.exists() else []
    if not mp4s:
        pytest.skip("Local MP4 videos not present (Git-ignored large media artifacts)")

    assert len(mp4s) == 4
    for mp4 in mp4s:
        assert mp4.stat().st_size > 50_000, f"Suspiciously small MP4: {mp4}"
        cap = cv2.VideoCapture(str(mp4))
        try:
            assert cap.isOpened(), f"OpenCV failed to open {mp4}"
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, frame = cap.read()
            assert ok and frame is not None, f"Failed to decode first frame of {mp4}"
            assert (w, h) == (1280, 720), f"Expected 1280x720 for {mp4.name}, got {(w, h)}"
            assert n_frames >= 50, f"Too few frames ({n_frames}) in {mp4.name}"
        finally:
            cap.release()

        gif = mp4.with_suffix(".gif")
        assert gif.exists() and gif.stat().st_size > 20_000, f"Missing/tiny GIF preview {gif}"
        with Image.open(gif) as gim:
            assert getattr(gim, "n_frames", 1) >= 20
            assert gim.width == 640

    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            names = set(zf.namelist())
            assert "through-week4/index.html" in names
            assert "through-week4/manifest.json" in names
            assert "through-week4/README.md" in names
            assert sum(1 for n in names if n.startswith("through-week4/images/") and n.endswith(".png")) == 10
            assert sum(1 for n in names if n.startswith("through-week4/images/") and n.endswith(".svg")) == 10
            assert sum(1 for n in names if n.startswith("through-week4/videos/") and n.endswith(".mp4")) == 4
            assert sum(1 for n in names if n.startswith("through-week4/videos/") and n.endswith(".gif")) == 4


def test_week5_showcase_manifest_html_images_and_video_integrity():
    """Verify Week 5 visual showcase (6 PNG+SVG figures, offline HTML, manifest, local MP4/GIF & ZIP)."""
    w5_dir = REPO_ROOT / "reports" / "visualizations" / "week5"
    w5_zip = REPO_ROOT / "reports" / "visualizations" / "GoalX_Week5_Negative_Evidence.zip"
    if not (w5_dir / "manifest.json").exists():
        pytest.skip("Week 5 showcase not generated yet")

    manifest = json.loads((w5_dir / "manifest.json").read_text(encoding="utf-8"))
    html = (w5_dir / "index.html").read_text(encoding="utf-8")
    assert (w5_dir / "README.md").exists()
    assert not re.search(r'(?:src|href)=["\']https?://', html, flags=re.IGNORECASE)
    assert manifest["counts"]["png_figures"] == 6
    assert manifest["counts"]["svg_figures"] == 6

    for art in manifest["artifacts"]:
        rel = art["output_filename"]
        full = w5_dir / rel
        if art["kind"] in ("figure_png", "figure_svg"):
            assert full.exists() and full.stat().st_size > 1000
            assert rel in html
            if art["kind"] == "figure_png":
                with Image.open(full) as im:
                    assert im.width >= 1000 and im.height >= 500
            else:
                assert "<svg" in full.read_text(encoding="utf-8")[:600]
        elif art["kind"] in ("animation_mp4", "animation_gif"):
            assert rel in html

    mp4s = sorted((w5_dir / "videos").glob("*.mp4")) if (w5_dir / "videos").exists() else []
    if mp4s:
        assert len(mp4s) == 1
        cap = cv2.VideoCapture(str(mp4s[0]))
        try:
            assert cap.isOpened()
            ok, frame = cap.read()
            assert ok and frame is not None
            assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (1280, 720)
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 30
        finally:
            cap.release()
        gif = mp4s[0].with_suffix(".gif")
        assert gif.exists() and gif.stat().st_size > 20_000
        with Image.open(gif) as gim:
            assert gim.width == 640 and getattr(gim, "n_frames", 1) >= 20

    if w5_zip.exists():
        with zipfile.ZipFile(w5_zip, "r") as zf:
            names = set(zf.namelist())
            assert "week5/index.html" in names and "week5/manifest.json" in names and "week5/README.md" in names
            assert sum(1 for n in names if n.startswith("week5/images/") and n.endswith(".png")) == 6
            assert sum(1 for n in names if n.startswith("week5/images/") and n.endswith(".svg")) == 6


def test_week6_showcase_manifest_html_images_and_video_integrity():
    """Verify Week 6 visual showcase (6 PNG+SVG figures, offline HTML, manifest, local MP4/GIF & ZIP)."""
    w6_dir = REPO_ROOT / "reports" / "visualizations" / "week6"
    w6_zip = REPO_ROOT / "reports" / "visualizations" / "GoalX_Week6_Identity_Reentry.zip"
    if not (w6_dir / "manifest.json").exists():
        pytest.skip("Week 6 showcase not generated yet")

    manifest = json.loads((w6_dir / "manifest.json").read_text(encoding="utf-8"))
    html = (w6_dir / "index.html").read_text(encoding="utf-8")
    assert (w6_dir / "README.md").exists()
    assert not re.search(r'(?:src|href)=["\']https?://', html, flags=re.IGNORECASE)
    assert "Through Week 4.1" not in html, "Week 6 gallery must not display outdated Week 4.1 heading"
    prov = manifest.get("provenance", {})
    for req_k in (
        "week6_benchmark_baseline_commit",
        "locked_week6_experiment_commit",
        "week6_1_closure_audit_commit",
        "generator_source",
        "evaluation_result_sources",
    ):
        assert req_k in prov and prov[req_k], f"Missing provenance key {req_k} in Week 6 manifest"
    assert "final_committed_asset_revision" not in prov, "Placeholder revision string must not exist in manifest"
    assert "recorded_in_git" not in json.dumps(manifest), "Placeholder provenance text must not appear in manifest"
    gs = prov["generator_source"]
    assert re.fullmatch(r"[0-9a-f]{64}", gs["script_sha256"]), "generator_source.script_sha256 must be a valid SHA-256"
    assert re.fullmatch(r"[0-9a-f]{64}", gs["theme_sha256"]), "generator_source.theme_sha256 must be a valid SHA-256"
    assert re.fullmatch(r"[0-9a-f]{64}", gs["experiment_config_sha256"]), "experiment_config_sha256 must be a valid SHA-256"
    assert isinstance(prov["evaluation_result_sources"], list) and len(prov["evaluation_result_sources"]) >= 3
    for src in prov["evaluation_result_sources"]:
        assert re.fullmatch(r"[0-9a-f]{64}", src["sha256"]), f"Invalid SHA-256 for {src.get('path')}"
    assert manifest["n_static_figures"] == 6
    assert manifest["n_videos"] == 1

    for art in manifest["assets"]:
        rel = art["output_filename"]
        full = w6_dir / rel
        if art["asset_type"] in ("png", "svg") and rel.startswith("images/"):
            assert full.exists() and full.stat().st_size > 1000
            assert rel in html
            if art["asset_type"] == "png":
                with Image.open(full) as im:
                    assert im.width >= 1000 and im.height >= 500
            else:
                assert "<svg" in full.read_text(encoding="utf-8")[:600]
        elif art["asset_type"] in ("mp4", "gif"):
            assert rel in html

    mp4s = sorted((w6_dir / "videos").glob("*.mp4")) if (w6_dir / "videos").exists() else []
    if mp4s:
        assert len(mp4s) == 1
        cap = cv2.VideoCapture(str(mp4s[0]))
        try:
            assert cap.isOpened()
            ok, frame = cap.read()
            assert ok and frame is not None
            assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (1280, 720)
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 50
        finally:
            cap.release()
        gif = mp4s[0].with_suffix(".gif")
        assert gif.exists() and gif.stat().st_size > 20_000
        with Image.open(gif) as gim:
            assert gim.width == 640 and getattr(gim, "n_frames", 1) >= 20

    if w6_zip.exists():
        with zipfile.ZipFile(w6_zip, "r") as zf:
            names = set(zf.namelist())
            assert "week6/index.html" in names and "week6/manifest.json" in names and "week6/README.md" in names
            assert sum(1 for n in names if n.startswith("week6/images/") and n.endswith(".png")) == 6
            assert sum(1 for n in names if n.startswith("week6/images/") and n.endswith(".svg")) == 6
