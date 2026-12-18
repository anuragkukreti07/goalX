# Known limitations

## Real pretrained inference

- The only real-image evidence is a prior one-image run of official pretrained `yolov8s.pt` with CUDA and SAHI. It detected two people and no accepted ball. A one-image smoke run does not establish match performance, accuracy, or stable identities.
- No project-specific detector was present. The pretrained COCO model is general-purpose and is not fine-tuned for football footage.
- Synthetic fixture detections and reports are explicitly labelled and must never be presented as real footage, model predictions, accuracy evidence, or match analytics.
- A reusable deterministic fixture is available from `scripts/create_synthetic_fixture.py --out-dir <folder>`; its companion JSON and README label all outputs as synthetic.

## Synthetic integration evidence

- The 50-frame generated sequence, deterministic detections, assigned synthetic teams, ground-plane coordinates, known homography, and pitch background are software fixtures only. The full PowerShell pipeline consumes these inputs with detection skipped and labels its HTML output as synthetic; it does not measure football performance.

## Missing SoccerNet data

- No Hugging Face token was available. Three attempts to download the public SoccerNet tracking test archive did not complete; cached partial chunks are not valid data. No local SoccerNet video or match-level result was verified.
- SoccerNet raw single-camera tracking video is subject to its access approval and NDA process. This integration work does not repeat dataset downloads.

## Unit tests

- Python 3.12.10 in `.venv312`: **14 passed in 144.23s**, including CLI flag/help checks, downstream synthetic stages, and the complete PowerShell integration run. Python 3.13 `.venv` remains preserved.

## Manual calibration requirements

- Real coordinate projection needs manually selected image-to-pitch landmark correspondences, a reviewed homography, and a suitable pitch image. Synthetic calibration fixtures are only mathematical tests.
- Pixel-to-pitch scale, frame rate, camera-motion handling, and event thresholds need review for each real broadcast source before research interpretation.
- The existing ignored `outputs_193/homography_data.npz` was not validated against local real match video.

## Remaining defects and execution limits

- Full real-match analytics and accuracy evaluation remain unverified until approved video and manual calibration inputs are available.
- The full synthetic PowerShell run writes nonempty tracking and broadcast-overlay MP4s on this machine. Other Windows installations may have different FFmpeg or codec availability. These synthetic videos are not match footage.
- Pass networks need usable possession transitions. When none are extracted, the pipeline writes a schema-stable empty pass CSV; that file is not evidence of passes.
- Trained model-predicted xG is optional. The report labels missing xG predictions unavailable and distinguishes them from the heuristic xG term used by clutch scoring.
- xG model training, temporal xG training, and detector fine-tuning were not run.
- Python 3.12.10 dependencies installed successfully in a separate `.venv312`; `pip check` is clean, CUDA 12.8 is available on the RTX 5060 Laptop GPU, and the complete suite passed 14 tests. The original Python 3.13 `.venv` remains intact.
