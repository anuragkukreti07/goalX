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

## Week 2: Projective Camera Simulator & Causal Kinematic Baselines

See `docs/WEEK2_SIMULATOR_AND_BASELINES.md` for full geometry, assumptions, and results:

- `visibility/camera.py`: parameterized projective broadcast camera (`ProjectiveCamera`,
  `H_pitch_to_img`/`H_img_to_pitch`, unclipped + pitch-clipped trapezoidal polygons,
  numerical conditioning & horizon guards).
- `visibility/policies.py`: 4 causal 25 Hz synthetic camera policies (`tight_follow`,
  `medium_broadcast`, `wide_tactical`, `high_lag_broadcast`) with pan/zoom lag, dead-zone,
  and deterministic jitter.
- `visibility/visibility_sim.py`: 4-class missingness taxonomy separating
  `camera_excluded_offscreen` from independent synthetic `in_fov_detector_miss`.
- `baselines/contract.py`, `baselines/kinematic.py`: standardized `PredictionRecord` contract
  and causal training-free `B0–B3` kinematic baselines (non-oracle exact OU-Kalman `B3`) plus
  oracle-conditioned geometric ablation `B4_oracle_conditioned_fov_ablation` (`±5.0 m` stadium
  apron support, safe adaptive+grid conditioning with explicit infeasible abstention,
  `uses_oracle_visibility_category=True`).
- `configs/week2_benchmark.json`, `evaluation/data_loader.py`, `evaluation/week2_metrics.py`,
  `evaluation/week2_benchmark.py`, `evaluation/week2_plots.py`, `evaluation/test_week2.py`:
  reproducible DFL LOMO, Fortuna grouped sensitivity, Metrica zero-shot, 4-policy check,
  7 diagnostic plots, overall + age-windowed coverage accounting, consistent `Support \ V_t`
  KDE/HDR scoring, and 18 causality/geometry/sampler-safety/oracle/coverage unit tests.

## Week 3: Evaluation Protocol, Calibration & Leakage Audit

See `docs/WEEK3_EVALUATION_PROTOCOL.md` for full specifications and audit findings:

- Period-scoped composite evaluation keys (`(period, frame_id, entity_id)`, `(period, frame_id)`,
  `(period, frame_id, margin, grid_step)`, `(period, entity_id)`) in `evaluation/week2_metrics.py`
  and `evaluation/week2_benchmark.py`, preventing cross-period timestamp interleaving.
- Tail-safe particle subsampling (`np.linspace(0, m-1, 64, dtype=int)`), 50/80/90/95% HDR
  signed/absolute calibration stratified by category, age band, and horizon, explicit KDE
  subsampling denominators, `validate_metric_denominators()`, and `compute_paired_match_comparisons()`.
- `evaluation/week3_audit.py`: 10-match period/frame identity audit, age-window sensitivity
  (`5/10/15/20 s`), KDE subsampling bias audit, Energy Score MC/particle sensitivity, support-margin,
  KDE grid resolution, and seed stability audits.
- `evaluation/test_week3_evaluation.py`: 9 deterministic regression, FDE-censoring, KDE-cache, denominator-validator, and spy-based train/test leakage tests.

## Week 4 & Week 4.1: Context-Aware Off-Screen State Estimation (`B5`) & Scientific Audit

See `docs/WEEK4_CONTEXT_AWARE_ESTIMATION.md` for the data/causality audit, formulation, negative controls, and failure-case analysis, and `docs/WEEK4_1_B5_SCIENTIFIC_AUDIT.md` for the Week 4.1 scientific integrity and robustness audit (Audits A–F):

- `visibility/visibility_sim.py` (`simulate_ball_observations`): camera-masked + independent Markov-dropout ball observation simulator (leaves player visibility and `B0–B4` bit-for-bit untouched).
- `baselines/context.py`: strictly causal, non-oracle (`uses_oracle_visibility_category=False`), provider-role-free generalized/tempered product-of-Gaussians fusion baselines (`B5_team_shape_context`, `B5_ball_delta_ablation`, `B5_team_ball_combined`) with optional `fast_ci` / `corr_inflated` fusion modes, `all_history` / `ema` / `rolling_window` pair-memory modes, and bit-for-bit fallback to `B2`.
- `configs/week4_context.json`, `evaluation/week4_benchmark.py`: 7-fold DFL LOMO, Fortuna grouped sensitivity, 3-match Metrica zero-shot, `NC_shuffled_team` / `NC_shuffled_ball` diagnostic perturbations, contextual strata, and episode failure-case analysis.
- `evaluation/week4_1_audit.py`: Week 4.1 scientific audit script evaluating `B2`-vs-`TeamOnly` and inter-vote residual dependence, fusion alternatives (`tempered_pog`, `fast_ci`, `corr_inflated`), co-observation selection bias & temporal staleness (`all_history`, `rolling_300s`, `ema_180s`, `ema_60s`), availability-preserving & camera-consistent negative controls (`NC_in_frame_id_swap`, `NC_avail_preserving_*`), camera FOV mass consistency, and 4-policy / synthetic dropout robustness.
- `evaluation/test_week4_context.py`: 10 deterministic causality, invisible-ball, non-oracle, exact `B2`-fallback, team-shift, period-isolation, split-protocol leakage spy, fusion-mode, EMA/rolling-window, and in-frame ID-swap tests.

## Week 5 & Week 5.1: Camera-Aware Negative Evidence & Scientific Closure Audit

See `docs/WEEK5_CAMERA_AWARE_NEGATIVE_EVIDENCE.md` (including Section 11 Week 5.1 Scientific Closure Audit) and `reports/visualizations/week5/index.html`:

- `visibility/camera_uncertainty.py`: sanitized `EstimatedCameraObservation` (strips simulator `ball_input` and true polygons), causal AR(1) homography noise simulator (`CAMERA_NOISE_PRESETS`), projective Gaussian-CDF camera-inclusion probability `q_t(x)`, and frame-shuffled, +60 s circular-shifted, and 30 s block-permuted camera negative controls.
- `baselines/negative_evidence.py`: strictly non-oracle (`uses_oracle_visibility_category=False`), non-recursive current-frame deterministic 2D Gauss-Hermite (`9×9`) probabilistic negative-observation update `P(D_t=0 | x) = 1 - eta * q_t(x) * p_det` with quadrature-normalized unbounded-`R^2` posterior NLL, quadrature-weighted Energy Score, and adaptive `25×25` local-grid-approximated non-Gaussian HDR scoring (exact analytical Gaussian prior identity at `strength=0`).
- `configs/week5_negative_evidence.json`, `evaluation/week5_benchmark.py`: pilot + 10-match benchmark (7 DFL LOMO + 3 Metrica zero-shot, non-oracle train-only `p_det` tuning), Ablations A–D (`p_det`, camera noise/mismatch, `0%–25%` dropout, 4 policies), and failure-case diagnostics.
- `evaluation/week5_1_closure_audit.py`: Week 5.1 scientific closure audit — extended `p_det ∈ [0.50, 0.99]` train-only DFL LOMO & Metrica zero-shot curves, `9×9 / 13×13 / 17×17` GH vs `101×101` dense integration & `25×25 / 41×41 / 61×61` HDR convergence across 4 synthetic regimes + 1,000 real `J03WMX` records, and temporally smooth camera controls (`NC_circular_shift_camera_60s`, `NC_block_permute_camera_30s`) across all 10 matches.
- `visualisation/build_week5_showcase.py`: generates Week 5's 6 PNG/SVG figures, 1280×720 MP4 + GIF replay, offline `index.html`, `manifest.json`, `README.md`, and ZIP archive.
- `evaluation/test_week5_negative_evidence.py`: 7 deterministic tests for sanitization, causality, projective `q_t(x)`, `strength=0` exact prior identity, density normalization, non-oracle category invariance, smooth camera negative controls, and Gauss-Hermite / HDR numerical convergence.

## Week 6: Identity Continuity & Probabilistic Re-Entry Association

See `docs/WEEK6_IDENTITY_CONTINUITY_AND_REENTRY.md` and `reports/visualizations/week6/index.html`:

- `identity/fragmentation.py`: strict non-leakage fragmentation protocol producing sanitized `FragmentedPeriodStream` (randomized anonymous `TRK_XXXXXX` IDs, shuffled per-frame ordering, noisy team cues, optional Level B real image crops) separated from evaluation-only `FragmentationGroundTruth`.
- `identity/dormant_state.py`: online full-pitch dormant-identity & spatial state manager (`OnlineIdentityStateManager`) maintaining monotonically growing `B2`, online `B5` (learned strictly over online identity hypotheses), and non-recursive Week 5 `B5_neg_ev` predictive Gaussians.
- `identity/association.py`: causal `R0–R5` baselines including explicit `I_unknown` null hypothesis, consistent retained-candidate-graph acceptable-edge global 1-to-1 Hungarian assignment (`_solve_r5_global_assignment`), and exact/Williams-Lau BP bipartite marginalization (`row_sum == 1`, `col_sum <= 1`, zero cross-component bleed).
- `identity/metrics.py`: association precision/recall/F1, Top-K recall, ID switches, fragmentation, complete retained-edge NLL/Brier/ECE, evaluation-only GT predecessor pruning accounting, coverage-vs-accuracy Pareto curves, and downstream full-pitch spatial reconstruction consequences.
- `identity/soccernet_level_b.py`: Level B real broadcast loader reading directly from `data/external/soccernet-gsr-2024/valid.zip` (`58` sequences + strictly causal single-frame 57-dim torso+shorts HSV/Lab appearance descriptors from real `1080p` RGB crops).
- `configs/week6_identity.json`, `evaluation/week6_benchmark.py`, `evaluation/week6_level_b_soccernet.py`, `evaluation/week6_1_closure_audit.py`, `evaluation/week6_1_1_consistency_audit.py`: Level A 10-match benchmark (7 DFL LOMO + 3 Metrica zero-shot + ablations), Level B 58-sequence real broadcast benchmark, Week 6.1 scientific closure audit, and Week 6.1.1 R5 candidate-graph & assignment consistency audit (DFL, Metrica, Level B, and `DFL-MAT-J03WMX` pruning trade-off).
- `visualisation/build_week6_showcase.py`: generates Week 6's 6 PNG/SVG figures, 1280×720 MP4 + GIF pitch replay, offline `index.html`, reproducible content-addressed provenance `manifest.json` (SHA-256 + Git blob digests, zero placeholders), `README.md`, and ZIP archive.
- `evaluation/test_week6_identity.py`: 15 deterministic tests covering persistent-ID stripping, controlled 12-entity metamorphic permutation invariance, strict causality, global 1-to-1 duplicate prevention, `I_unknown` & symmetric-ambiguity abstention, monotonic dormant uncertainty growth, causal appearance descriptors, exact recall denominator, temporal camera alignment & zero B2 double-counting, rank->5 full-distribution confidence scoring, Williams-Lau BP row/column constraints, consistent candidate-graph pruned-edge forbidding, sub-threshold blocking elimination, accepted-edge invariants, and evaluation-only GT pruning accounting.

## Visual Research Showcase & Output Standard

See `docs/EXPERIMENT_OUTPUT_STANDARD.md` and `reports/visualizations/through-week4/index.html`:

- `visualisation/pitch_theme.py`: reusable GoalX scientific palette, FIFA-proportioned pitch renderer, Gaussian HDR ellipses, PNG+SVG saver, and offline HTML gallery template.
- `visualisation/generate_through_week4_figures.py`, `visualisation/generate_through_week4_animations.py`, `visualisation/build_showcase_through_week4.py`: generates all 10 PNG/SVG scientific figures, 4 split-screen 1280×720 H.264 MP4 + GIF tracking-based simulated-camera replays, offline `index.html`, `manifest.json`, `README.md`, and shareable ZIP archive.
- `evaluation/test_showcase_visualizations.py`: automated validation for reusable theme utilities, PNG/SVG dimensions, OpenCV MP4 decoding, GIF previews, offline HTML zero-CDN compliance, manifest provenance, and ZIP integrity.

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
