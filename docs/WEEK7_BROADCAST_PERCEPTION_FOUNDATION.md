# Week 7 — Raw Broadcast Perception: Calibration, Detection & Imputation Baselines

**Branch:** `feat/week7-broadcast-perception`  
**Base:** `main` at merge commit `009075d28a2a47a9f248b0bdc4a09320329000f5`  
**Status:** Research plan / first implementation contract

## 1. Research objective

Move GoalX from full-pitch tracking with simulated camera fragmentation and annotated-box real-video experiments to a causal perception front-end operating on raw broadcast pixels.

The persistent objective is not merely visible-player tracking. GoalX estimates a probabilistic full-pitch game state behind a partial, moving, single-camera observation process. It must represent camera uncertainty, detection failure, occlusion, camera exclusion, identity uncertainty and context-inferred players separately. A single broadcast view cannot uniquely identify or localize every off-screen player; uncertainty and abstention are first-class outputs.

Week 7 must avoid claiming end-to-end perception until the estimator itself receives image-derived detections and camera geometry rather than SoccerNet's annotated `bbox_image` / `bbox_pitch`.

## 2. Repository baseline and reusable components

The existing research branch is now integrated into `main`; the prior feature branches have been fast-forwarded to the same merge commit. Week 7 starts from a fresh branch.

Existing code that can be reused after audit:

- `research/real_data/visibility/camera.py`: projective pinhole camera simulator and validated planar homographies. This is simulation/geometry infrastructure, not an image-derived camera estimator.
- `research/real_data/calibration/homography_eval.py`: evaluation harness for supplied correspondences / supplied H matrices. It is not a keypoint or line detector.
- `research/real_data/loaders/soccernet_gsr.py`: streams SoccerNet GSR labels and exports pitch/camera annotations for evaluation.
- `research/real_data/identity/soccernet_level_b.py`: real JPEG decoding and causal appearance crops, but its current visible positions and crops are obtained using annotated boxes and pitch contacts.
- `src/goalx/ps1_cv/detect_players_full.py`: YOLOv8 person/ball detector, with SAHI slicing for full-pitch imagery. Its base COCO detector needs a measured broadcast-video baseline; do not assume the default weights are a football-specialist detector.
- `src/goalx/ps1_cv/track_players.py`: ByteTrack image-space tracker. It currently has no appearance Re-ID or camera-motion compensation in the online association path.
- `src/goalx/ps1_cv/homography_picker.py` and `calibrate_full_pitch.py`: manual point-click calibration tools, not automatic frame-by-frame calibration.
- `src/goalx/ps1_cv/project_tracks.py`: footpoint projection code. Its hard image-edge filter discards detections near frame boundaries and must not be reused in a research observation adapter; boundary players are important evidence, not invalid rows. Its optical-flow camera movement correction must be evaluated separately from geometric field calibration.

Do not replace or weaken the Week 0–6 scientific contracts.

## 3. Literature and external baselines

### 3.1 Camera and field geometry

**PnLCalib — Gutiérrez-Pérez & Agudo, Computer Vision and Image Understanding 267, article 104712 (April 2026).**  
https://doi.org/10.1016/j.cviu.2026.104712  
Code: https://github.com/mguti97/PnLCalib

PnLCalib uses image-derived field keypoints and line detections, fits a 3D soccer camera model, and refines it by jointly optimizing point and line evidence. It is a strong primary reference for our raw-pixel calibration baseline. Its published repository currently pins an older Python/PyTorch stack (including PyTorch 2.3.1 / Python 3.9 in its environment); do not install its requirements into `.venv312`. Build an isolated optional environment or run it as a separate baseline. The code is GPL-2.0-or-later, its released weights are CC BY 4.0, and bundled third-party components have their own licenses. Do not copy upstream source or weights into GoalX until attribution and compatibility are reviewed.

**BroadTrack — Magera et al., WACV 2025.**  
https://arxiv.org/abs/2412.01721  
Code: https://github.com/evs-broadcast/BroadTrack

BroadTrack couples field detectors to camera/tripod priors and a temporal broadcast-camera model. The authors report halving mean reprojection error and improving Jaccard by more than 15% on SoccerNet calibration, with a qualitative 20-minute sequence. Its elevated fixed-tripod assumptions are useful for continuous main-camera shots, but must not be assumed valid through camera cuts, replays or unusual camera positions. It is a temporal camera baseline, not a universal camera model.

**Viewpoint-Invariant Soccer Pitch Registration Using Geometric and Learned Features — Cuevas, Berjón & García, Journal of Visual Communication and Image Representation 2026, article 104781.**  
https://doi.org/10.1016/j.jvcir.2026.104781  
Supplementary material: https://www.gti.ssr.upm.es/data/viewpoint-invariant-soccer-pitch-registration-using-geometric-and-learned-features

This is a particularly relevant broadcast-view alternative to a keypoint-only pipeline. It combines white field markings (lines and ellipse arcs), grass-band delimitations and a playing-field mask. Rich primitive labels, intersection patterns and projective cross-ratio invariants are used to prune candidate matches and score homography hypotheses using bidirectional mask agreement and reprojection error. It reports strong results on LaSoDa and fully automatic registration. It is a valuable geometric comparison / fallback when point correspondences are sparse or the camera is highly oblique. The supplementary site provides results and material; verify exact reusable code/model availability before assuming it can be installed as a package.

**Universal Protocol to Benchmark Camera Calibration for Sports — Magera et al., CVPRW 2024.**  
https://arxiv.org/abs/2404.09807

A planar homography alone may hide errors in the recovered 3D camera. GoalX should report both pitch-plane projection quality and, where appropriate, 3D reprojection / field-geometry consistency. No single scalar reprojection score is sufficient.

**TacticalCalib — End-to-End 6-DoF Camera Pose Regression for Tactical Camera Calibration, WACV 2026.**  
https://openaccess.thecvf.com/content/WACV2026/papers/Fan_TacticalCalib_End-to-End_6-DoF_Camera_Pose_Regression_for_Tactical_Camera_Calibration_WACV_2026_paper.pdf

This is adjacent rather than a direct main-camera broadcast baseline. It targets elevated, wide tactical views (often near full-field), not frequent zooming/partial-view TV coverage. Its HRNet/Lanczos spatial encoding and offset-based sub-pixel keypoint localization feed a query-driven 6-DoF pose regressor. It reports 78.2% JaC@5° on its selected SoccerNet-2023 tactical-view subset, above its reported PnLCalib result of 76.7%, and zero-shot evaluation on 200 World Cup 2014 frames. Important reproducibility correction: although one abstract/contribution sentence calls it “training-free”, its methodology explicitly trains the network for 100 epochs on a filtered 7,418-image SoccerNet tactical-view subset. Treat it as a trained, viewpoint-specific model, not a plug-and-play training-free camera estimator. It is a later comparison if GoalX obtains a suitable tactical-camera domain; not the first main-broadcast implementation.

### 3.2 Off-screen player state

**Training-Free Off-Screen Player Imputation for Broadcast-Based Spatial Football Analytics — Choi, arXiv:2607.11548 (13 July 2026).**  
https://arxiv.org/abs/2607.11548  
Code: https://github.com/nowayfootball/offscreen-impute

This is a directly overlapping and mandatory comparison. It introduces a causal role-anchored centroid-voting method: visible teammates vote for a full-team centroid using their pre-update role offsets, then offsets are updated by EMA. It improves downstream pitch-control and team-share errors against ignore / last-seen / formation-anchor baselines in a simulated viewport over three Metrica matches (games 1–2 development; game 3 held-out). At a 44 m viewport it reports hidden-player median position errors 9.7–11.6 m and team-share error 4.5–4.7 percentage points. The paper explicitly notes that roughly 50–57% of hidden-player samples exceed 9.6 s and median position error in that long-gap stratum rises to 15.6–16.9 m. Do not overstate its generalization: three matches, a horizontally panning viewport without camera tilt/zoom, and no match-to-match statistical population estimate. Its real-broadcast case-study footage/pipeline is not included in the public code release.

GoalX must independently reproduce this as a named baseline (proposed ID: `B6_team_centroid_voting`) and benchmark it against B2, B5, B5+NegEv and our identity-aware estimates. Important implementation detail: the paper calls this role-anchored voting, but its released reference implementation stores offsets under `(team, player_id)` and therefore uses player-specific, identity-indexed offsets rather than a shared semantic role-class template. GoalX should preserve that distinction in the name and implementation. Do not claim novelty for centroid voting or identity-conditioned formation-offset imputation. Preserve the distinction that the paper's B4 is a deterministic point imputer, whereas GoalX's existing B5/R5 system carries distributions, identity hypotheses, camera evidence and explicit abstention. The B6 comparison must report both an ideal persistent-ID input and a realistic R5-assigned identity input; the first is an oracle-identity comparison, not an end-to-end result.

### 3.3 Learned trajectory imputation and long-term tracking

**Graph Imputer — Omidshafiei et al., Scientific Reports 12, 8638 (2022).**  
https://www.nature.com/articles/s41598-022-12547-0

This is the closest earlier learned off-screen player method: a graph-network variational autoencoder trained on 105 proprietary EPL tracking matches, with past-and-future observations in 9.6-second trajectory windows and a simulated broadcast camera. It is a useful bidirectional/offline comparator, but it is not a causal online baseline and its protocol differs from GoalX's unbounded off-screen gaps.

**MIDAS — Trajectory Imputation in Multi-Agent Sports with Derivative-Accumulating Self-Ensemble (ECML-PKDD 2025).**  
Code: https://github.com/gkswns95/MIDAS

MIDAS is a learned set-transformer / derivative-accumulating self-ensemble for sports trajectory imputation. Its authors evaluate a broadcast-camera missingness pattern on soccer tracking, alongside agent-wise and uniform missingness. It is an important learned comparison for a later offline-smoothing / trained-imputation track, but its reference stack uses PyTorch 1.10.1 and Python 3.8.18; do not transplant those dependencies into GoalX or the current `.venv312`. It is not the first Week 7 implementation because it changes the research question from training-free causal online estimation to a trained, context-dependent imputer.

**McByte++ — Training-Free Long-Term Multi-Object Tracking for Sports Video Analytics (16 Aug 2026 preprint).**  
https://arxiv.org/abs/2608.15688  
Code: https://github.com/tstanczyk95/McBytePlusPlus

The official code is now public (Apache-2.0 repository; review the licences of bundled YOLOX, EdgeTAM, ByteTrack, torchreid / GTA-link components and model weights separately). It combines tracking-by-detection, conditional camera-motion compensation, EdgeTAM mask propagation and online Re-ID when new tracklets appear. Its README reports SoccerNet-Tracking 2023 HOTA 64.3 / IDF1 78.6 with online Re-ID; the detector is SportsMOT-pretrained YOLOX-X, and the reported FPS excludes detection time. The README and mask manager state that current EdgeTAM processing loads all frames for a sequence at once, which is a material memory constraint. The installation guide targets Linux, Python 3.10, GCC 10.5, CUDA 12.8, PyTorch 2.9.1 / torchvision 0.24.1 and NumPy 1.24.4. This is now a serious candidate image-space tracker baseline, but run it in a separate environment on short clips first; do not modify `.venv312`. Compare it both with a common externally supplied detection set (tracker-only) and its SportsMOT detector (full pipeline), clearly separating the two. Do not fuse its re-ID output with R5 until the independent tracker comparison is understood.

### 3.4 Player detection and tracking

**SoccerNet 2025 Challenges Results — Giancola et al., arXiv:2508.19182 (26 Aug 2025).**  
https://arxiv.org/abs/2508.19182

The 2025 Game State Reconstruction leaderboard reports top GS-HOTA 63.90 (KIST-GSR), 63.81 (Constructor.Tech), 62.76 (lianyou) and 61.64 (Playbox & MIXI). This is the appropriate public end-to-end visible-player benchmark context. GS-HOTA jointly rewards pitch localization and identity attributes (role, team, jersey); it is not an off-screen position metric. A separate 2025 GSR pipeline report describes a YOLOv5m detector, SegFormer-based camera parameter estimator, DeepSORT plus Re-ID, orientation prediction, jersey recognition and tracklet merging, and reports 63.81 GS-HOTA for the 2024 challenge winner. These are strong pipeline components to compare, but not evidence that the full-pitch hidden roster can be recovered from a single broadcast view.

**Cue-Level Fusion for Robust Soccer Player Tracking — Hu et al., Journal of Imaging 12(10), 512 (14 Oct 2026).**  
https://doi.org/10.3390/jimaging12100512  
https://pmc.ncbi.nlm.nih.gov/articles/PMC13705825/

The paper evaluates YOLOv8m detections, ECC affine camera-motion compensation, DeepSORT with OSNet appearance features, AFLink tracklet linking and a subtractive team-colour veto on SoccerNet SN-Tracking (57 train, 49 test sequences). It reports +19 HOTA from adding OSNet appearance features and 64.31 HOTA for its best configuration; the team veto adds +2.22 HOTA / +4.04 AssA over its AFLink control. Treat these as reported results on that paper's exact split/configuration, not directly comparable to GoalX results. A hard team veto is risky when team classification is uncertain or when officials/ball are present; GoalX should gate its effect by team-cue confidence and explicitly test outlier categories.

**Concurrent Validity of CV Player Tracking Software — Crang et al., first published 5 May 2026.**  
https://doi.org/10.1177/22150218261445834

On one World Cup match compared with TRACAB, reported position RMSE ranged from 1.68 to 16.39 m across providers/configurations. The tactical feed generally provided better detection coverage than the programme feed; errors were especially problematic when players were undetected. This is a practical warning: do not report only position error conditional on detection. Report coverage, missingness and accuracy separately.

## 4. Week 7 work packages

### W7-A — Reproduce a current off-screen baseline

Implement `B6_team_centroid_voting` in the GoalX baseline contract without modifying the locked historical Week 0–6 JSONs.

Requirements:
- Strictly causal: each visible player votes using the stored offset from before the current-frame update.
- Update offsets only from current visible observations after the centroid vote.
- Require at least three usable voters for the voting path; explicitly implement and count fallbacks.
- Reset / isolate state by match and period; no source IDs are available inside the estimator.
- Do not use future observations, GT team labels, visibility categories, camera polygons or GT positions at inference.
- Use actual GoalX team/noisy-team cue settings and run team-ablated and team-noise tests.
- Start with deterministic point estimates. Do not invent a Gaussian covariance. If adding distributions, derive and calibrate their covariance as a separate experiment.
- Compare position error by gap-age, hidden-zone pitch-control MAE, team control-share error and fallback share. Use DFL LOMO and Metrica zero-shot, with the existing match-group split rules.

### W7-B — Raw-pixel camera calibration adapter

Create a clean image-to-camera/pitch calibration interface and a PnLCalib adapter as an optional external backend. First validate on a small, sequence-grouped subset of real SoccerNet GSR RGB frames.

Minimum contract:
- Input is decoded image pixels plus image dimensions and timestamp only.
- Output includes camera/pitch transform, camera-model type, inlier/evidence counts, reprojection residuals, quality flags and uncertainty or an explicitly marked unavailable uncertainty.
- Retain raw detections of line/keypoint evidence and the coordinate convention in provenance.
- Keep calibration ground-truth labels in the evaluator only. Never pass annotated pitch lines/keypoints/camera metadata to inference.
- Evaluate frame-wise PnLCalib against a simple geometry baseline and a temporally constrained baseline inspired by BroadTrack on uninterrupted shots.
- Add shot-cut / replay / low-evidence gating before temporal smoothing. A camera cut must reset or branch camera state, not force continuity.
- Report median, p95 and tail reprojection error; pitch-plane overlap / projection error; failure / abstention rate; temporal reprojection jitter; and calibration uncertainty coverage if supported.

The old `homography_eval.py` is an evaluation harness, not a calibration model. Extend only after designing a separate inference module. Do not call a supplied GT homography an estimate.

### W7-C — Visible player detections and image-space tracklets

Use the existing YOLOv8 + SAHI and ByteTrack modules only as initial baselines. They must be benchmarked on broadcast images; do not assume their existing defaults are calibrated for small, overlapping broadcast players.

- Record raw image detections (class, bbox, confidence, image scale, source model/version).
- Project an ankle/foot contact estimate—not bbox centre—to pitch only when calibration is valid.
- Keep image-space tracklets separate from R5 identity hypotheses.
- Add camera-motion compensation and a trained appearance Re-ID baseline only after establishing detector and tracker baselines. Evaluate McByte++ as an external image-space tracker candidate, with separate same-detections and native-SportsMOT-detector experiments; keep its image-space IDs distinct from GoalX R5 identities.
- Do not discard boundary detections using the legacy hard edge filter in `project_tracks.py`.
- Preserve unmatched and low-confidence detections; do not silently turn a detection miss into an off-screen event.

### W7-D — Integration boundary

The first integrated experiment may feed live detections and estimated pitch points into an image-derived calibration/tracking layer, then into existing B2/B5/negative-evidence/R5 state estimation. Keep each uncertainty source separate:
1. detection confidence / missed detection,
2. image-to-pitch calibration uncertainty,
3. image-space tracking / re-identification uncertainty,
4. full-pitch off-screen state uncertainty.

Do not fuse them into one ad hoc confidence scalar.

## 5. Data and evaluation protocol

- Use the locally acquired SoccerNet GSR validation archive for RGB frames and its annotations for evaluation only. Verify the local sequence count and archive hash before fixing the split manifest; official task pages report 57 train / 59 validation / 50 test clips while the existing local manifest refers to the acquired validation archive and earlier loader reports 58, so resolve this discrepancy from the actual ZIP listing rather than hardcoding either figure.
- Keep sequence-level groups intact. No random adjacent-frame train/test split.
- Use DFL/Metrica only for off-screen full-pitch state evaluation and controlled viewport experiments. They do not provide raw broadcast RGB for camera perception.
- SoccerNet GSR person labels cover annotated persons in the video; do not assume complete off-camera player ground truth. The Level B visible-player benchmark is not a hidden-player position benchmark.
- The public SoccerNet raw tracking video split is NDA-gated in the existing data manifest; do not attempt to bypass it. SoccerTrack v2 is also recorded as gated (HTTP 403); do not bypass.
- Keep `data/external/` ignored and do not add raw datasets, model weights, or generated benchmark JSONs to Git.

## 6. Environment and licensing constraints

- Do not modify or upgrade `.venv312`.
- PnLCalib's published environment targets an older Python/PyTorch stack; McByte++ targets Python 3.10 / PyTorch 2.9.1 / CUDA 12.8 on Linux. Use separate optional environments or external processes; test compatibility with the RTX 5060/CUDA runtime before selecting GPU execution. Do not install either stack into the GoalX core environment.
- Review PnLCalib's GPL-2.0-or-later code and CC BY 4.0 weights before copying any implementation or assets. Prefer a separately installed external baseline plus a thin GoalX adapter. McByte++ itself is Apache-2.0, but verify each included third-party component and checkpoint before redistribution. Maintain third-party attribution.
- The centroid-voting reference implementation is MIT-licensed, but implement and validate the algorithm independently and cite the paper/repository in GoalX's report.

## 7. Week 7 acceptance criteria

Week 7 is not closed merely because a model runs. It must produce:

1. A reproducible `B6_team_centroid_voting` baseline and a fair comparison to GoalX B2/B5/B5+NegEv.
2. A raw-image calibration adapter with a clearly stated output contract, an inference/evaluation separation test, a reproducible small benchmark and documented failures.
3. A measured detector / image-space tracker baseline with coverage and error accounting.
4. A first end-to-end demonstration on real broadcast frames whose visible player positions are independently generated from pixels. The demonstration must label any remaining GT-assisted components.
5. A report, machine-readable outputs under ignored `data/external/normalized/week7_outputs/`, static PNG+SVG figures, MP4/GIF where useful, offline HTML gallery, README, manifest and tests per `docs/EXPERIMENT_OUTPUT_STANDARD.md`.

## 8. Suggested execution order

1. Confirm branch / data / environment state and build a small sequence manifest.
2. Implement and unit-test B6 independently, then run the held-out off-screen comparison.
3. Create the PnLCalib adapter in an isolated optional environment; validate single-frame outputs before adding temporal logic.
4. Add shot-cut gating and compare BroadTrack-style temporal calibration only on uninterrupted shot segments.
5. Benchmark existing YOLO + ByteTrack on raw frames; retain image-space tracklets and footpoints.
6. Integrate these components behind a causal interface to R5 only after each stage passes its independent checks.

**Week 7 research claim discipline:** camera calibration, player detection, tracking, Re-ID and deterministic role-offset imputation are established prior art. GoalX's target contribution is their uncertainty-aware, causal composition into a full-pitch state estimator that distinguishes what is seen, missed, occluded, camera-excluded, identity-uncertain and context-inferred.
