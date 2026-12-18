# Invisible-player reconstruction benchmark

## Scientific protocol

The benchmark separates `observations` (the only predictor input) from
`ground_truth` (metrics only). For each player, a camera visibility trajectory
defines contiguous disappearance intervals of 0.5, 1, 2, 3 and 5 seconds.
Sampling rate, camera path, viewport size, match, annotation source and random
seed must be stored with each run. Camera paths include fixed, pan, zoom and
pan-plus-zoom conditions. The current pitch-space mask is explicitly a
simulated visibility experiment; it is not a calibrated broadcast projection.

Baselines implemented in `research/real_data/baselines/reconstruct.py` are last
observed position, constant velocity, constant-velocity Kalman filter,
role-conditioned robust positional prior, and a metre-scaled reproduction of
goalX `ghost_tracks.py`. Predictors accept only observations preceding the
target frame. Errors are in metres; aggregation reports mean displacement and
per-interval final displacement. Role, duration, pan/zoom and trajectory
plausibility should be stratified when a full-field sample is available.

## Current evidence and limitation

No valid baseline scores are reported yet. SoccerTrack M2's game-state payload
is gated for this authenticated account. SoccerNet validation data is being
acquired, but visible-camera annotations cannot by themselves establish the
true position of a person wholly outside the image. The controlled benchmark
must not score synthetic off-camera players as though they were measured.

When only visible annotations are available, a separately named artificial
dropout test may evaluate tracking continuity for annotated players during
label dropout; it must not be reported as full off-screen reconstruction.
The full-field runner requires complete per-frame trajectories as its
evaluation reference and applies a moving, variable-width/height pitch-space
viewport. It reports per-method errors by duration, role and camera condition,
plus speed and out-of-pitch plausibility checks. These are not measured yet.

An auxiliary validation run is available on the full 750-frame `SNGS-021`
annotation sequence. It artificially withholds one visible identity's labels
inside otherwise contiguous annotated runs and scores all five baselines. The
target remains in the source image during these intervals, so these results
measure annotation-dropout trajectory prediction only. They are not camera
occlusion or off-screen reconstruction results. The machine-readable report is
kept under `data/external/soccernet-gsr-2024/annotation-dropout-results.json`.

Run configuration: SoccerNet GSR 2024 v1.3, sequence `SNGS-021`, 25 fps,
`Labels-GameState.json`, five horizons (0.5, 1, 2, 3, 5 seconds), up to two
deterministic dropout starts per track and duration, and all five baselines.
There are 18,414 scored positions per baseline. Coordinates are shifted from
centre-origin pitch metres by `(52.5, 34)` for the goalX ghost implementation;
the unresolved axis sign is a reflection and does not affect displacement
error. The role prior uses SoccerNet's available person roles (player,
goalkeeper, referee), not tactical positions such as defender or midfielder.

| Baseline | MDE (m) | FDE (m) |
|---|---:|---:|
| Last observed | 2.522 | 3.454 |
| Constant velocity | 2.364 | 3.659 |
| Kalman constant velocity | 3.037 | 4.172 |
| Role-conditioned positional prior | 2.573 | 3.780 |
| goalX ghost tracks | 3.386 | 4.147 |

Per-duration MDE/FDE in metres:

| Baseline | 0.5 s | 1 s | 2 s | 3 s | 5 s |
|---|---:|---:|---:|---:|---:|
| Last observed | 0.590 / 1.051 | 1.179 / 2.087 | 2.004 / 3.709 | 2.533 / 4.695 | 3.292 / 6.311 |
| Constant velocity | 0.348 / 0.877 | 0.774 / 1.882 | 1.586 / 3.496 | 2.316 / 5.071 | 3.362 / 7.751 |
| Kalman constant velocity | 1.137 / 1.480 | 1.604 / 2.472 | 2.461 / 4.410 | 2.721 / 5.170 | 4.062 / 8.045 |
| Role-conditioned prior | 0.443 / 1.004 | 0.929 / 2.109 | 1.696 / 3.549 | 2.541 / 5.299 | 3.632 / 7.711 |
| goalX ghost tracks | 1.700 / 2.622 | 2.241 / 2.804 | 2.957 / 4.125 | 3.471 / 5.198 | 3.993 / 6.445 |

Mean predicted step speeds were 0.00, 1.81, 1.45, 2.07 and 1.55 m/s in the
same baseline order; the shares above 12 m/s were 0%, 0.48%, 0%, 0.24% and
2.48%. Predictions outside the pitch rectangle were 7.51%, 8.66%, 9.81%,
4.95% and 0%, respectively. The ghost baseline clamps predictions to that
rectangle, so its zero outside-pitch rate is a property of that implementation,
not independent evidence of physical plausibility.

Errors grow with horizon. Constant velocity has the lowest overall MDE in this
proxy; the Kalman and ghost variants do not improve the overall scores. These
numbers must not be carried over to genuine broadcast off-screen recovery.
