# goalX

goalX is a modular football video analytics research project. This checkout contains computer vision, tracking, pitch projection, trajectory analytics, tactical analytics, report generation, and research modules. The checked-in files are the source of truth: the older pitch drawing, frame extraction, interactive calibration, full-pitch calibration, and full-frame player detector scripts are absent from this revision.

## Windows setup

From PowerShell in the repository root:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
```

The setup script uses Python 3.12 when available, otherwise Python 3.13, creates `.venv`, installs dependencies and editable goalX, and checks the PyTorch CUDA runtime. For FFmpeg support, it attempts a per-user winget install when `ffmpeg` is not already on `PATH`.

Detailed machine assumptions, package setup, GPU checks, and troubleshooting are in [docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md).

## Dataset

The official SoccerNet Python API remains available through `scripts/download_soccernet.py`. The default request is the legacy tracking test split:

```powershell
.\.venv\Scripts\python.exe scripts\download_soccernet.py --task tracking --split test
```

The current public 2023 tracking annotation archive can also be requested with `--task tracking-2023 --split test`. Raw single-camera tracking videos are access controlled by SoccerNet and require Hugging Face approval and acceptance of its NDA. See [docs/DATASET_STATUS.md](docs/DATASET_STATUS.md).

## Available pipeline

This revision currently includes frame-sequence inference (`detect_ball.py`), ByteTrack association (`track_players.py`), static or per-frame homography projection (`project_tracks.py`), trajectory smoothing, spatial analytics, event extraction, all six `ps2_ml` modules, report generation, and research extensions. Interactive camera calibration and pitch image generation are not present, so supply an existing calibration `.npz` and pitch image to projection. No sample video or detection weights are committed.

Once frame JPEGs, a homography file, and a pitch image are available:

```powershell
.\scripts\run_pipeline.ps1 `
  -FramesDir data\raw_videos\tracking\test\SNMOT-193\img1 `
  -Homography data\homography_data.npz `
  -Pitch data\pitch_map.png
```

The default model is the pretrained Ultralytics `yolov8s.pt`; ball detections use COCO class 32. To reuse existing detections, provide `-SkipDetection` after placing `outputs\windows\detections.csv`. Pipeline logs are written under `logs\` and results under `outputs\windows\`.

Training utilities exist in `ps3_ml/train_xg.py`, `ps4_research/temporal_xg.py`, and `ps4_research/fine_tune_yolo.py`. They are not required for inference and must not be run for reproduction of the existing inference pipeline.

See [docs/PIPELINE_EXECUTION_REPORT.md](docs/PIPELINE_EXECUTION_REPORT.md) for this migration's actual execution evidence and remaining requirements.
