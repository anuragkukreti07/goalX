# Repository and Windows environment audit

Audit date: 2026-12-09 (machine local time, Asia/Kolkata)

## Repository

- Working directory: `C:\Users\Anurag\Projects\goalX`
- Origin: `https://github.com/anuragkukreti07/goalX.git` (fetch and push)
- Branch: `codex/windows-portability`; `main` remains unchanged
- GitHub CLI: `gh 2.103.2`; authenticated to `anuragkukreti07` with repo scope
- Git identity: `Anurag Kukreti <kukretianurag85@gmail.com>`
- Git worktree was clean at initial inspection. Existing ignored `outputs_193/` assets were not modified or removed.

## Host evidence

- Windows 10 (provided host description)
- Python initially registered: 3.13.14. Python 3.12.10 was installed through winget during this session; this checkout's `.venv` was created with Python 3.13.14 before the Python 3.12 installation completed.
- NVIDIA driver 610.74; `nvidia-smi` reported CUDA UMD 13.3
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU, 8,151 MiB reported VRAM
- C: drive free space at inspection: 635,381,260,288 bytes (~592 GiB)
- GitHub CLI installed and authenticated
- FFmpeg 9.1 installed with winget in the per-user WinGet packages directory. Current PowerShell process does not yet see the refreshed PATH; executable is under `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg.Shared_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build-shared\bin\ffmpeg.exe`.
- No Hugging Face token file was present at `%USERPROFILE%\.cache\huggingface\token` during inspection.

## Checkout discrepancies

The original README and requirements file contained stale instructions, including Linux activation syntax, `--break-system-packages`, a training command, and commands for modules not present here. The invalid shell command block was removed from `requirements.txt`; the README now reflects the checked-in files.

Missing from this checkout despite older documentation: `draw_pitch.py`, `extract_frames.py`, `homography_picker.py`, `calibrate_full_pitch.py`, and `detect_players_full.py`. The PS2 team/formation/pitch-control/radar/overlay modules are present. Other existing code includes `detect_ball.py`, `track_players.py`, `project_tracks.py`, smoothing, spatial analytics, event extraction, pass network/action classifier/reporting, research extensions, and `auto_homography/`.

## Source and tests

All Python source files parsed with `ast.parse` before changes. Further importability and runtime test results are recorded in `PIPELINE_EXECUTION_REPORT.md` after the environment is complete.

Notable established defects fixed in this branch:

- `detect_ball.py` defaulted its COCO ball class to 0 even though `yolov8s.pt` uses class 32 for sports ball.
- `smooth_tracks.py` interpolated missing ball positions despite its stated contract to preserve gaps.
- `project_tracks.py` hardcoded the SNMOT-193 image directory and always attempted optical-flow compensation. It now accepts `--frames-dir`, derives the image dimensions, permits projection without a dataset-specific path, and avoids applying optical-flow correction on top of per-frame homographies.
- Static homography loading now accepts either the project's `H` key or a `homography` key.
- `requirements.txt` had non-requirement shell pipeline commands appended after dependencies. Those invalid lines have been removed.
- The master orchestrator pointed at absent `detect_players_full.py` and `showcase_radar.py` modules and passed detector arguments that `detect_ball.py` does not accept. It now uses the checked-in detector and visualizer interfaces, and only adds evaluation when a ground-truth directory exists.
- The checked-in configuration referenced a missing `yolov8_football_v1.pt` checkpoint; its default now uses the public pretrained `yolov8s.pt` COCO model.
- Added a frame-sequence validator that checks numbered JPEGs, file validity, missing-frame gaps without filling them, and sampled image dimensions before inference.
- Replaced removed NumPy 1.x aliases (`np.float`) in the vendored ByteTrack matching code with explicit `float64` dtypes for NumPy 2 compatibility.
- Replaced ByteTrack's unavailable Windows `cython_bbox` extension with vectorised NumPy IoU, keeping its assignment and tracking algorithm while removing an unnecessary compiled dependency.
- Configured UTF-8 output in the package entry point on Windows; the first real CLI tracking run exposed a legacy cp1252 stdout failure when printing progress and summary symbols.

## Final verification

- Parsed 62 Python files with `ast.parse`; PowerShell parser accepted both Windows scripts.
- `.venv` passes `pip check`; detailed package versions, GPU operation, test results, and inference smoke evidence are in `PIPELINE_EXECUTION_REPORT.md`.
- The setup script completed with CUDA-enabled PyTorch and FFmpeg discoverable; no system-Python packages were used for the project.
- The test archive request was attempted three times through the official SoccerNet downloader. It did not complete; retained incomplete cache chunks are documented in `DATASET_STATUS.md`.
