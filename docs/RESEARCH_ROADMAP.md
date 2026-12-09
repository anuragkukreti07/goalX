# GoalX Six-Week Research Roadmap (Locked)

This roadmap defines the scoped, evidence-driven research plan for GoalX on branch `feat/offscreen-research`.

## Core Scientific Position

1. **Probabilistic, camera-aware state estimation:** Exact, unique coordinate reconstruction of completely off-screen players from a single moving broadcast camera is mathematically unidentifiable. GoalX targets calibrated uncertainty-aware state estimation—distinguishing directly observed players, missed in-view detections, visually occluded players, off-screen players outside the camera frustum $\mathcal{V}_t$, identity-uncertain tracks, and context-inferred states.
2. **No hallucinated precision:** The system must never present single-point conditional means or heuristic ghost tracks as measured ground-truth coordinates or verified identities when evidence is inadequate.
3. **Explicit operating modes:**
   - **Primary mode — Online causal filtering:** Estimates state at frame $t$ using only observations and camera frustums up to $t$ ($\mathcal{O}_{1:t}, \mathcal{V}_{1:t}$). Strict causal-leakage invariants apply.
   - **Secondary mode — Offline post-match smoothing:** Conditioning on future re-entries ($\mathcal{O}_{1:T}, \mathcal{V}_{1:T}$) is explicitly separated and never mixed into causal benchmarks.
4. **Tiered dataset strategy:**
   - **Tier-B full-pitch tracking (immediately active):** DFL / IDSSE Bundesliga (7 elite matches, 25 Hz optical tracking + events, CC BY 4.0) and Metrica Sports sample data (full-pitch tracking + events). Used for camera-frustum visibility simulation, off-screen modeling, and controlled falsification experiments.
   - **Real broadcast visible-player data:** SoccerNet GSR 2024 (`valid.zip`, 25 fps single-camera broadcast). Used strictly for visible-player tracking, PTZ camera calibration evaluation, and fitting empirical broadcast camera frustum trajectories—never as off-screen player ground truth.
   - **Conditional Tier-A sources (out of scope until access is granted):** SoccerTrack v2 (gated Hugging Face full-pitch 4K panoramas for virtual-PTZ end-to-end tests) and WorldPose. No access gates or NDAs are bypassed.
5. **Training-free baselines before neural learning:** Properly tuned kinematic, geometric FOV-complement, and causal role-anchored centroid baselines must be established and statistically challenged before any learned neural architecture (e.g., compact Set-Transformer / GNN) is justified.

---

## Six-Week Execution Plan

| Week | Phase | Primary Objective | Exit Gate |
|---|---|---|---|
| **Week 0** | Foundation Freeze & Branch Setup | Preserve `feat/real-data-foundation`; establish `feat/offscreen-research`; reconcile stale documentation against verified local artifacts; lock roadmap and canonical schemas. | Clean branch history, reconciled manifest/README, zero tracked raw data, baseline tests passing. |
| **Week 1** | Full-Pitch Dataset Acquisition & Verified Data Foundation | Acquire and checksum-verify DFL/IDSSE (7 matches) and Metrica sample data; inspect native formats and coordinate conventions; implement streaming normalized tracking/event adapters; run integrity checks, visual sanity checks, and unit tests. | Verified canonical datasets on disk (Git-ignored), invertible coordinate transforms, automated adapter test suite passing. |
| **Week 2** | Calibrated Projective Broadcast FOV Simulator & Strong Baselines | Build a projective trapezoidal broadcast camera-frustum simulator $\mathcal{V}_t$ (ball-following with lag/zoom, calibrated against SoccerNet-GSR / broadcast visibility geometry); implement and tune causal baselines (Damped-CV, OU-Kalman, OU-Kalman + $\mathcal{V}_t^c$ truncation, causal role-anchored centroid voting). | Reproducible leave-one-match-out (LOMO) baseline benchmark on DFL + Metrica with proper scoring rules (NLL, Energy Score/CRPS, HDR coverage, MDE/FDE, FOV violation rate). |
| **Week 3** | Real-Data Camera Calibration & Broadcast Noise Characterization | Pair SoccerNet-GSR pitch-line annotations with canonical pitch coordinates; measure real per-frame homography error $\Sigma_{\text{proj}}(u,v)$; characterize real broadcast detection dropout, airborne ball parallax, and Re-ID break rates to parameterize noisy-input stress tests. | Verified per-frame metric calibration report on SoccerNet-GSR and empirical broadcast noise profile. |
| **Week 4** | Probabilistic Tactical Context Estimator (RTX 5060 8 GB) | Implement and train the minimal hybrid residual model (compact Role-Anchored Set-Transformer with FOV-masked 2D GMM head, `<1M` params at 5 Hz) under strict LOMO CV and causal invariants. | Complete ablation table (removing FOV, ball/phase, opponents, dynamic roles + context-shuffle placebo control) and match-clustered bootstrap statistical tests. |
| **Week 5** | Downstream Spatial Analytics & Uncertainty Propagation | Propagate calibrated off-screen spatial distributions into velocity-aware Monte Carlo Pitch Control, team-shape intervals, and anonymous role-slot occupancy; stress-test under broadcast-realistic noise and broken IDs. | Quantified hidden-zone Pitch Control fidelity and team-shape error vs. visible-only and training-free baselines; candid failure-mode documentation. |
