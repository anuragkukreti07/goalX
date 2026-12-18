# GoalX Week 6 Visual Showcase — Identity Continuity & Probabilistic Re-Entry

Open [`index.html`](index.html) directly in any browser (100% self-contained offline HTML, zero CDN dependencies).

## Contents
- `images/`: 6 scientific figures (`PNG` 200 DPI + `SVG` vector) covering Level A (10 full-pitch matches) and Level B (58 real SoccerNet GSR broadcast sequences + 15 real 1080p RGB crop sequences).
- `videos/`: 1 tracking-based simulated-camera 1280×720 H.264 MP4 + 640×360 GIF replay + poster frame (`01_identity_continuity_reentry_replay.*`, local Git-ignored).
- `manifest.json`: Full provenance metadata for every asset.

## Exact Regeneration Commands

```powershell
# 1. Level A 10-match synthetic fragmentation benchmark
.\.venv312\Scripts\python.exe research/real_data/evaluation/week6_benchmark.py

# 2. Level B real SoccerNet GSR broadcast benchmark
.\.venv312\Scripts\python.exe research/real_data/evaluation/week6_level_b_soccernet.py

# 3. Build this Week 6 visual showcase + shareable ZIP
.\.venv312\Scripts\python.exe research/real_data/visualisation/build_week6_showcase.py
```
