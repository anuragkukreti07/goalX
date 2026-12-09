# Pipeline execution report

Run date: 2026-12-09.

## Machine and repository checks

- Branch: `codex/windows-portability`; origin remains `https://github.com/anuragkukreti07/goalX.git`.
- `gh auth status`: authenticated as `anuragkukreti07`; Git user configured as Anurag Kukreti.
- `nvidia-smi`: NVIDIA RTX 5060 Laptop GPU, driver 610.74, CUDA UMD 13.3, 8,151 MiB VRAM reported.
- FFmpeg 9.1 installed through winget. Run `ffmpeg -version` from a new PowerShell session after PATH refresh.
- Python 3.12.10 installed; the in-progress project `.venv` uses Python 3.13.14.

## Environment installation

The first install attempt exposed that the previous `requirements.txt` contained un-commented old shell pipeline commands after the package list. These were removed. The Windows setup script completed successfully; definitive installed versions and CUDA checks are recorded under “Final executed evidence” below.

## Dataset / weights

No Hugging Face credential was found. Three official downloader attempts and their incomplete cache artifacts are recorded under “Final executed evidence” below. No checkpoint or dataset is committed to the repository.

## Code and automated verification

The migration adds deterministic tests for homography estimation with RANSAC outliers, reprojection and inverse mapping, Windows path save/load, bbox foot-point projection, out-of-canvas marking, gap-aware smoothing, missing ball positions, importability, and CLI help. No training command was run. Test command and results are appended here after execution.

## Real data pipeline

SoccerNet inference/evaluation could not be run because the dataset archive did not complete. A single-image football inference smoke test did run; details and output paths are recorded below. The missing calibration/frame-extraction components remain documented in `KNOWN_LIMITATIONS.md`.

## Final executed evidence (authoritative)

- Environment: `.venv` uses Python 3.13.14. Installed NumPy 2.5.4, Pandas 2.3.3, OpenCV 4.14.0, SciPy 1.18.1, scikit-learn 1.9.1, Shapely 2.2.0, NetworkX 3.7, Ultralytics 8.4.231, SAHI 0.14.2, SoccerNet 0.2.0, Hugging Face Hub 2.6.0, lap 0.5.14, pytest 9.2.0. `pip check` reported “No broken requirements found.”
- PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`, bundled CUDA 12.8. `torch.cuda.is_available()` was `True`; device was `NVIDIA GeForce RTX 5060 Laptop GPU`. CUDA tensor sum check returned `523776`.
- Ultralytics fetched official pretrained `yolov8s.pt` (~21.5 MB). On a real public football image, goalX detection used CUDA and SAHI and wrote `outputs\inference_smoke\detections.csv`: 2 person boxes, no ball candidate passing configured filters. This is a smoke test only.
- ByteTrack consumed that actual image and CSV and wrote `outputs\inference_smoke\tracked.csv`; it produced 2 unique player IDs over one frame. The first invocation found a Windows cp1252 output error; UTF-8 stream configuration fixed it and the retry completed.
- `.venv\Scripts\python.exe -m pytest -q`: **11 passed in 44.49s**. Python AST parsing passed for 62 Python files; PowerShell parser accepted `setup_windows.ps1` and `run_pipeline.ps1`; `pip check` passed.
- The public SoccerNet `tracking/test` transfer was attempted three times; it did not complete. Retained incomplete cache chunks are 3,064,032,465 bytes and 1,992,294,400 bytes, plus a zero-byte third chunk. They are not valid archives. No SoccerNet clip, homography calibration, full-match analytics, or evaluation was run.
- No training, fine-tuning, synthetic training, or generated evaluation metric was performed.
