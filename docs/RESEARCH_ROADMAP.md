# GoalX Week 0–6 Research Roadmap (Aligned)

This roadmap defines the locked seven-stage (Week 0–6) research sequence for GoalX on branch `feat/offscreen-research`.

## Core Scientific Position

1. **Probabilistic, camera-aware state estimation:** Exact, unique coordinate reconstruction of completely off-screen players from a single moving broadcast camera is mathematically unidentifiable. GoalX targets calibrated uncertainty-aware state estimation—distinguishing directly observed players, missed in-view detections, visually occluded players, off-screen players outside the camera frustum $\mathcal{V}_t$, identity-uncertain tracks, and context-inferred states.
2. **No hallucinated precision:** The system must never present single-point conditional means or heuristic ghost tracks as measured ground-truth coordinates or verified identities when evidence is inadequate.
3. **Explicit operating modes:**
   - **Primary mode — Online causal filtering:** Estimates state at frame $t$ using only observations and camera frustums up to $t$ ($\mathcal{O}_{1:t}, \mathcal{V}_{1:t}$). Strict causal-leakage invariants apply.
   - **Secondary mode — Offline post-match smoothing:** Conditioning on future re-entries ($\mathcal{O}_{1:T}, \mathcal{V}_{1:T}$) is explicitly separated and never mixed into causal benchmarks.
4. **Tiered dataset strategy:**
   - **Tier-B full-pitch tracking (active):** DFL / IDSSE Bundesliga (7 elite matches, 25 Hz optical tracking + events, CC BY 4.0) and Metrica Sports sample data (3 full-pitch matches + events). Used for camera-frustum visibility simulation, off-screen modeling, and controlled falsification experiments.
   - **Real broadcast visible-player data:** SoccerNet GSR 2024 (`valid.zip`, 25 fps single-camera broadcast). Used strictly for visible-player tracking, PTZ camera calibration evaluation, and fitting empirical broadcast camera frustum trajectories—never as off-screen player ground truth.
   - **Conditional Tier-A sources (out of scope until access is granted):** SoccerTrack v2 (gated Hugging Face full-pitch 4K panoramas) and WorldPose. No access gates or NDAs are bypassed.
5. **Training-free baselines before conditional neural learning:** Strong, properly tuned kinematic, geometric FOV-complement, and tactical training-free baselines must be rigorously evaluated before any learned neural model is justified. **Neural model training in Week 5 is strictly conditional** on Week 4 training-free baselines leaving a practically meaningful, statistically supported error/calibration gap.

---

## Evaluation Split & Generalization Plan (Addressing Fortuna Düsseldorf Overlap)

Inspection of the 7 DFL/IDSSE matches revealed that **5 of 7 matches (`J03WOH`, `J03WOY`, `J03WPY`, `J03WQQ`, `J03WR9`) are Fortuna Düsseldorf home matches** in the 2. Bundesliga (and omit referee tracking), while only 2 matches (`J03WMX`, `J03WN1`) are 1. Bundesliga matches with distinct clubs. With 10 full-pitch matches total (7 DFL + 3 Metrica), statistical generalization claims must remain conservative and match-clustered:

1. **Primary evaluation — Leave-One-Match-Out (LOMO) cross-validation** across the 7 DFL matches (reporting episode-level and match-clustered bootstrap confidence intervals; never treating adjacent frames as independent samples).
2. **Grouped team-held-out sensitivity analysis** — where feasible, evaluate holding out all 5 Fortuna Düsseldorf matches as a single team group (testing against the 2 non-Fortuna Bundesliga matches, and vice versa) so team-specific formation memorization cannot inflate metrics.
3. **External zero-shot generalization — Metrica Sports (3 matches)** — evaluated zero-shot without retraining/re-tuning hyperparameters on Metrica.

No broad population-level generalization claims will be made beyond what this 10-match sample count can support.

---

## Week 0–6 Execution Sequence

| Week | Phase | Primary Objective | Exit Gate |
|---|---|---|---|
| **Week 0** | Foundation Freeze & Branch Setup | Preserve `feat/real-data-foundation`; establish `feat/offscreen-research`; reconcile stale documentation against verified local artifacts; lock roadmap and canonical schemas. | Clean branch history, reconciled manifest/README, zero tracked raw data, baseline tests passing. *(Complete)* |
| **Week 1** | Full-Pitch Data Acquisition & Verified Normalization | Acquire and checksum-verify DFL/IDSSE (7 matches) and Metrica sample data (3 matches, incl. FIFA/EPTS); inspect native formats, DFL ball attributes (`Z`, `BallStatus`, `BallPossession`), and coordinate conventions; implement hardened streaming adapters, validators, visual sanity checks, and deterministic tests. | Verified canonical full-pitch foundation on disk (Git-ignored), hardened tracking/event validators, invertible coordinate transforms, and automated test suite passing. *(Complete)* |
| **Week 2** | Projective Camera-Frustum Simulator & Corrected Training-Free Baselines | Build a projective trapezoidal broadcast camera-frustum simulator $\mathcal{V}_t$ (ball-following with pan/zoom lag) replacing the rectangular pitch-space mask; fix and tune core kinematic/geometric training-free baselines (`Last-Observed`, windowed `Damped-CV`, properly tuned `OU-Kalman`, and `OU-Kalman + FOV-complement truncation`). | Reproducible projective-FOV simulation and corrected kinematic/geometric baseline scores on DFL + Metrica. |
| **Week 3** | Evaluation Metrics, Benchmark Protocol & Leakage Controls | Finalize the probabilistic benchmark harness: proper scoring rules (NLL, Energy Score / 2D CRPS), HDR calibration & sharpness, horizon/role/phase stratification, FOV/kinematic plausibility checks, causal-mutation leakage tests, context-shuffle placebo controls, and match-clustered block bootstrap testing (LOMO + grouped Fortuna check + zero-shot Metrica). | Locked, leakage-tested benchmark suite ready to score tactical baselines fairly. |
| **Week 4** | Training-Free Team-Shape OU, Role-Anchored Centroid Voting & Ball/Phase Conditioning | Implement and evaluate training-free tactical estimators: causal role-anchored team centroid voting (de-biasing viewport shift), team-shape Ornstein-Uhlenbeck drift, and possession/ball/phase conditioning (leveraging DFL `ball_status` and `ball_possession` where available) combined with $\mathcal{V}_t^c$ constraints. | Complete Week 4 falsification comparison against Week 2 kinematic + FOV baselines, establishing whether a meaningful residual gap exists to justify learned modeling. |
| **Week 5** | Identity/Re-Entry Layer & **Conditional** Compact Learned Model | Implement identity/re-entry uncertainty tracking (separating known IDs from anonymous role-slot occupancy when tracks fragment across long exits). **Conditionally**—*only if Week 4 training-free baselines leave a practically meaningful remaining gap*—implement and evaluate a compact residual model (RTX 5060 8 GB budget, `<1M` params at 5 Hz) under the locked Week 3 protocol. | Verified re-entry / anonymous-slot handling and explicit go/no-go evidence on whether learned modeling beats Week 4 training-free baselines. |
| **Week 6** | Final Validation, Integration, Uncertainty-Aware Visualization & Research Demonstration | Propagate calibrated off-screen spatial distributions into downstream velocity-aware Monte Carlo Pitch Control and team-shape intervals; stress-test under broadcast-realistic noise/calibration error; produce uncertainty-aware visual demonstrations and final candid research report. | Complete end-to-end verified research demonstration with calibrated uncertainty overlays and candid failure-mode analysis. |
