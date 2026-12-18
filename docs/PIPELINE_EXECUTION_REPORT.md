# Pipeline execution report

Run date: 2026-12-09. Branch: `codex/windows-portability`.

## Real pretrained inference evidence

- The prior Windows migration ran the official pretrained Ultralytics `yolov8s.pt` model with CUDA and SAHI on one real public football image. It wrote `outputs\inference_smoke\detections.csv` with two person boxes and no ball candidate passing the configured filters. This is a single-image inference smoke test only; it is not a match analytics result or an accuracy evaluation.
- ByteTrack consumed that real-image CSV and wrote `outputs\inference_smoke\tracked.csv` with two player IDs over one frame.
- No model was trained or fine-tuned during either session. No synthetic detection was used to evaluate model accuracy.

## Synthetic integration evidence

- `scripts/create_synthetic_fixture.py --out-dir <folder>` creates a deterministic fixture: 50 numbered generated images, synthetic player and ball bounding boxes, team assignments, ground-plane coordinates calculated from a known affine homography, and a generated pitch background. Metadata and a README explicitly say synthetic; these images and detections are mathematical software fixtures, not football footage or model predictions.
- The test executes tracking, projection, smoothing, spatial analytics, event extraction, team assignment, formation detection, pitch control including its heatmap CSV, clutch scoring, tactical radar generation, ball interpolation, pass network, action classification, player rating, and velocity heatmaps. The full Windows PowerShell orchestrator also completed offside and momentum analytics, tracking video, broadcast overlay video, and HTML report generation. It checks each expected output exists and is nonempty.
- The generated report is labelled `SYNTHETIC INTEGRATION FIXTURE - NOT MATCH ANALYTICS`. It labels absent trained xG predictions as unavailable. Synthetic outputs do not support real football conclusions.
- Synthetic video outputs are verified as software products only; they are not genuine broadcast footage.

## Unit tests and CLI contracts

- Existing Python 3.13 environment remains intact at `.venv` (Python 3.13.14).
- Python 3.12 environment: `.venv312\Scripts\python.exe` (Python 3.12.10). Installed NumPy 2.5.4, Pandas 2.3.3, OpenCV 4.14.0, Matplotlib 3.11.2, SciPy 1.18.1, scikit-learn 1.9.1, Shapely 2.2.0, NetworkX 3.7, Ultralytics 8.4.231, SAHI 0.14.2, SoccerNet 0.2.0, Hugging Face Hub 2.6.0, LAP 0.5.14, and pytest 9.2.0. All resolved Windows Python 3.12 wheels installed; `pip check` reported “No broken requirements found.”
- PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`, bundled CUDA 12.8. `torch.cuda.is_available()` was `True`; device was `NVIDIA GeForce RTX 5060 Laptop GPU`.
- `.venv312\Scripts\python.exe -m pytest -q`: **14 passed in 144.23s**. This includes module `--help` for each PowerShell invocation, static flag-contract checks, direct stage/output tests, and a complete synthetic run of `scripts/run_pipeline.ps1` with detection explicitly skipped.
- `run_pipeline.ps1` now prefers `.venv312` when present, checks that expected stage files were written, invokes tactical radar with its single supported parser, and requests documented pitch-control heatmap generation.

## Python 3.12 and CUDA

- Python 3.12.10 is installed. `.venv312` is separate from the original Python 3.13 `.venv`.
- The environment installed the official PyTorch CUDA 12.8 wheels (`torch` and `torchvision` CPython 3.12 Windows builds). Runtime verification reports CUDA available on the RTX 5060 Laptop GPU; `pip check` is clean.

## Missing SoccerNet data

- No Hugging Face credential was found. The public SoccerNet `tracking/test` transfer was attempted three times and did not complete. Incomplete cache chunks are not valid archives. No SoccerNet clip, full-match inference, or SoccerNet evaluation was run.
- Dataset access remains subject to SoccerNet's approval and NDA process. The pipeline does not download data as part of this integration test.

## Manual calibration requirements

- Real projection requires manually selected image-to-pitch correspondences and a validated homography, plus a pitch background image. The generated homography in the fixture is a known mathematical transform only.
- Pixel-to-pitch scale, frame rate, camera movement, and event thresholds need review against the real footage before interpreting spatial or physical metrics.

## Remaining defects and limits

- Real end-to-end analytics are unverified because approved SoccerNet frames and a reviewed real homography are unavailable. All synthetic-stage outputs are clearly labelled and are not football evidence.
- The Windows pipeline intentionally stops before projection if either `-Homography` or `-Pitch` is omitted. Detection still uses the official pretrained general-purpose YOLO checkpoint unless `-SkipDetection` is selected.
- The report treats predicted xG as optional and states when it is unavailable. The heuristic xG in clutch scoring must not be described as trained model xG.
- Pass-network outputs can be empty when valid possession transitions are absent; the stage now writes a schema-stable empty CSV rather than silently omitting its declared output.
- Video output was validated on the synthetic fixture on this machine. FFmpeg and codec availability may differ on other Windows installations.
- Training commands for xG, temporal xG, and YOLO fine-tuning remain excluded.
