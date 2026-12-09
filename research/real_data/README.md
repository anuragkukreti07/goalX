# Real-data research tools

All downloaded data and generated experiment outputs stay under
`data/external/` and are ignored by Git. Research source and deterministic
tests live here.

## Acquired SoccerNet validation data

The full public validation archive (`data/external/soccernet-gsr-2024/valid.zip`,
11,169,497,921 bytes, verified against Hub LFS SHA-256 in
`docs/DATASET_MANIFEST.md`) is present locally, alongside the earlier targeted
`SNGS-021` (annotation v1.3) sample artifacts. For lightweight re-sampling
without downloading the full archive, the remote ZIP range reader retrieves
only a selected sequence's labels and sampled frames:

```powershell
python research/real_data/loaders/remote_zip_sample.py `
  --sequence SNGS-021 --seconds 3 --stride 5 `
  --out data/external/soccernet-gsr-2024/validation_sample.zip `
  --full-label-out data/external/soccernet-gsr-2024/SNGS-021-Labels-GameState.json
```

Install the optional streaming parser outside `.venv312`:

```powershell
python -m pip install --target research/external/python_packages -r research/real_data/requirements-research.txt
$env:PYTHONPATH = (Resolve-Path research/external/python_packages).Path
python research/real_data/visualisation/soccernet_sample.py `
  --archive data/external/soccernet-gsr-2024/validation_sample.zip `
  --sequence SNGS-021 --out data/external/soccernet-gsr-2024/validation-sample.mp4
```

Package and normalize the full label member:

```powershell
python research/real_data/loaders/package_label_zip.py `
  --input data/external/soccernet-gsr-2024/SNGS-021-Labels-GameState.json `
  --out data/external/soccernet-gsr-2024/SNGS-021-labels-only.zip `
  --sequence SNGS-021
python research/real_data/loaders/soccernet_gsr.py `
  --archive data/external/soccernet-gsr-2024/SNGS-021-labels-only.zip `
  --out-dir data/external/soccernet-gsr-2024/normalized
python research/real_data/evaluation/annotation_dropout.py `
  --csv data/external/soccernet-gsr-2024/normalized/SNGS-021.csv `
  --fps 25 --sequence SNGS-021 `
  --out data/external/soccernet-gsr-2024/annotation-dropout-results.json
```

The annotation-dropout report is a motion-prediction proxy. It does not test
genuine off-camera athlete recovery.

## Full-pitch tracking adapters (DFL / IDSSE & Metrica)

Canonical schema (`docs/DATA_SCHEMA.md`) adapters and streaming validators for
full-pitch optical tracking datasets:

- `loaders/common_schema.py`: canonical 25-column tracking and 16-column event
  schemas, namespaced ID helpers, and `.csv.gz` streaming writer.
- `loaders/coordinates.py`: explicit invertible native-to-GoalX coordinate
  transforms (`dfl_tracking_to_goalx`, `dfl_event_to_goalx`, `metrica_to_goalx`,
  and backward-compatible `soccertrack_to_goalx`).
- `loaders/dfl_idsse.py`: streaming Sportec XML adapter for all 7 DFL/IDSSE
  matches (`data/external/dfl-idsse/`).
- `loaders/metrica.py`: streaming adapter for Metrica standard CSV (`Sample_Game_1`,
  `Sample_Game_2`) and FIFA/EPTS (`Sample_Game_3`) formats.
- `validation/inspect_dfl.py`, `inspect_metrica.py`, `validate_tracking.py`,
  `validate_events.py`, `visualize_sanity.py`: normalization, streaming integrity
  validation, event synchronization checks, and sanity plots.
- `evaluation/test_dataset_adapters.py`: deterministic fixture-based unit tests
  for coordinate transforms, entity typing, missing values, ID namespacing,
  event sync, and Git-ignore safeguards.

## Other tools

- `loaders/download_hf.py`: selected Hugging Face files with Hub size checks.
- `loaders/soccertrack_v2.py`: SoccerTrack's shipped COCO-style GSR adapter;
  calibration orientation flags must be established before use.
- `loaders/soccernet_gsr.py`: streaming COCO GSR normalization and pitch/camera
  calibration label export (requires `ijson`).
- `calibration/homography_eval.py`: held-out metric projection error harness.
- `visibility/run_occlusion.py`: explicitly simulated pitch-space viewport and
  baseline evaluation, requiring complete full-field reference trajectories.
- `baselines/reconstruct.py`: five deterministic predictors in metres.
- `evaluation/test_foundation.py`: coordinate, leakage, visibility and metric
  invariants.
