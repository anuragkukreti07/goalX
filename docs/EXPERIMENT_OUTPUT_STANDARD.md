# GoalX Experiment Output Standard (Permanent Weekly Contract)

Effective immediately (post-Week 4.1), **a GoalX research week is NOT presentation-complete merely because its benchmark JSON/CSV and Markdown report exist.** Every week that produces meaningful experimental results must also ship an offline, reproducible visual gallery and provenance manifest using the reusable visualization layer (`research/real_data/visualisation/pitch_theme.py`).

---

## 1. Required Weekly Artifacts

Every experimental research week `weekN` (e.g., `week5`, `week6`) MUST produce six synchronized deliverables:

| # | Deliverable | Standard Location | Git Policy |
|---|---|---|---|
| 1 | **Machine-readable results** (JSON/CSV) | `data/external/normalized/weekN_outputs/` | Git-ignored (`data/`) |
| 2 | **Human-readable research report** (with mandatory **Visual Outputs** section) | `docs/WEEKN_<TOPIC>.md` | Committed |
| 3 | **Static scientific figures** (both high-DPI `.png` and vector `.svg`) | `reports/visualizations/weekN/images/` | Committed (if reasonably sized) |
| 4 | **Data-driven animations** (`.mp4` H.264 + lightweight `.gif` preview) whenever temporal/spatial pitch behavior is relevant and supported by source data | `reports/visualizations/weekN/videos/` | Local only (Git-ignored if large) |
| 5 | **Reproducibility README & artifact manifest** (`manifest.json`) | `reports/visualizations/weekN/{README.md,manifest.json}` | Committed |
| 6 | **Self-contained offline HTML gallery** (+ optional shareable `.zip`) | `reports/visualizations/weekN/index.html` (+ `reports/visualizations/GoalX_WeekN.zip`) | `index.html` committed; `.zip` Git-ignored |

---

## 2. Mandatory **Visual Outputs** Section in Every Weekly Report

Every future weekly report (`docs/WEEKN_*.md`) must contain a top-level section titled:

```markdown
## Visual Outputs
```

That section must:
1. Link to `reports/visualizations/weekN/index.html` and `reports/visualizations/weekN/manifest.json`.
2. List every generated PNG/SVG figure and MP4/GIF animation with a 1–2 sentence explanation of what it demonstrates.
3. Explicitly document any visual output that could **not** be generated (e.g., missing codec, insufficient data, or non-temporal experiment) rather than silently omitting it.

---

## 3. Provenance & Scientific Integrity Rules

Every entry in `manifest.json` must record:
- `output_filename` (relative to the gallery directory)
- `description`
- `source_files` (authoritative benchmark/audit JSON/CSV files)
- `dataset` (and specific match/period where applicable)
- `method` (exact model/config identifier; never silently blend different experiments)
- `camera_policy`
- `evaluation_split`
- `commit_sha`
- `shows_ground_truth` (`true` / `false`; hidden GT overlays must be explicitly labeled **evaluation-only, unavailable to estimator**)
- `contains_synthetic_camera_or_dropout` (`true` / `false`; simulated-camera replays must never be presented as real broadcast video)
- `generation_command`

Additional non-negotiable rules:
- **Zero hardcoded headline numbers:** Read metrics directly from validated JSON/CSV outputs.
- **Zero silent mixing:** Keep DFL vs. Metrica, match-macro vs. pooled, oracle vs. non-oracle, and distinct experiment versions visually separated and labeled.
- **Zero fabricated positions or decorative AI football artwork:** Animations must render exact normalized timestamps and true/estimated coordinates only.
- **Offline HTML:** `index.html` must open locally via `file://` with zero external CDN `<script>`, `<link>`, or image dependencies.

---

## 4. Reusable Visualization Architecture

Future weeks should reuse the shared modules under `research/real_data/visualisation/` instead of rebuilding styling or HTML templates from scratch:

- `pitch_theme.py`: Shared colorblind-safe `PALETTE`, `apply_scientific_style()`, FIFA-proportioned `draw_football_pitch()`, `draw_gaussian_hdr()`, `save_figure_pair()` (PNG + SVG), and `render_offline_gallery_html()`.
- `build_showcase_through_week4.py`: Reference orchestrator pattern for loading validated JSONs, generating PNG/SVG + MP4/GIF assets, writing `index.html`, `manifest.json`, `README.md`, and packaging a shareable `.zip`.
- `research/real_data/evaluation/test_showcase_visualizations.py`: Reference automated validation gate verifying image dimensions, video decoding, HTML offline compliance, manifest completeness, and ZIP integrity.

---

## 5. Weekly Acceptance Checklist

Before marking any future research week complete, verify every item below:

- [ ] Machine-readable JSON/CSV benchmark results exist and are unmodified after visualization generation.
- [ ] All required PNG and SVG figures exist, are non-empty, and have readable dimensions (`>= 800 px` wide).
- [ ] All relevant MP4 videos and GIF previews exist, open/decode cleanly, and display clear legends, timestamps, and simulated-camera / evaluation-only GT disclaimers.
- [ ] `index.html` opens offline with zero external CDN dependencies and references every image and video listed in `manifest.json`.
- [ ] Every value plotted matches the validated benchmark/audit JSON source of truth.
- [ ] `manifest.json` records full provenance and caveats for every asset.
- [ ] The documented regeneration command executes cleanly from scratch.
- [ ] Any missing or unsupported visual output is explicitly documented in the report's **Visual Outputs** section.
- [ ] Automated visualization smoke/integrity tests pass alongside the repository test suite and `git diff --check`.
