# Native Windows setup

## Machine snapshot

This session ran in `C:\Users\Anurag\Projects\goalX`. The host has Windows 10, Python 3.13.14 (initial interpreter) and Python 3.12.10 (installed by winget), an RTX 5060 Laptop GPU with 8 GB VRAM, NVIDIA driver 610.74, and ~592 GiB free on C:. FFmpeg 9.1 was installed by winget. The winget installer updated PATH for new shells; the current shell may need reopening before `ffmpeg -version` resolves by command name.

## Install

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
```

The script creates the requested environment, installs packages from `requirements.txt`, installs goalX in editable mode, checks the PyTorch CUDA runtime, and attempts a per-user FFmpeg winget install if missing. It selects Python 3.12 when creating a new environment, falling back to Python 3.13. To preserve an older `.venv` and build a separate Python 3.12 environment, run `scripts/setup_windows.ps1 -EnvironmentName .venv312`. The pipeline prefers `.venv312` when present and otherwise uses `.venv`.

The setup script installs PyTorch from the official CUDA 12.8 wheel index before it installs the rest of `requirements.txt`; installing the requirements file by itself may select a CPU-only PyTorch build. The CUDA runtime is bundled with PyTorch; a separately installed CUDA toolkit is not required for inference. If GPU initialization fails, the detector selects CPU (`torch.cuda.is_available() == False`); inspect the reported PyTorch build and driver.

Verify after installation:

```powershell
.\.venv\Scripts\python.exe -c "import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
ffmpeg -version
```

## Run existing inference stages

The repository does not contain the older frame extraction or interactive calibration modules described in old README text. Provide an existing folder of numbered `.jpg` frames, a manually calibrated homography `.npz`, and a pitch image. The first pipeline stages (detector and ByteTrack) can run without the calibration files:

```powershell
.\scripts\run_pipeline.ps1 -FramesDir data\raw_videos\tracking\test\SNMOT-193\img1
```

To continue through projection and downstream available analytics:

```powershell
.\scripts\run_pipeline.ps1 `
  -FramesDir data\raw_videos\tracking\test\SNMOT-193\img1 `
  -Homography data\homography_data.npz `
  -Pitch data\pitch_map.png
```

The script validates numbered JPEGs and sampled decodes, requires actual frame files, validates stage inputs, uses the pretrained `yolov8s.pt` model (downloaded by Ultralytics if needed), writes outputs below `outputs\windows`, and logs PowerShell output below `logs`. Ball detection defaults to COCO class 32. It never creates mock detections or calibration points. The package configures UTF-8 stdout/stderr on Windows for progress bars and CLI summaries.

For an existing detection file, use `-SkipDetection` and provide `outputs\windows\detections.csv` first. The script still executes tracking and later stages if their inputs exist.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Test fixtures are deterministic mathematical/dataframe checks only; they are not match footage and must not be used as real evaluation input.
