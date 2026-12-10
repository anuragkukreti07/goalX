"""Visibility & missingness simulator distinguishing camera exclusion from in-FOV detector misses.

Missingness categories (never conflated):
- `visible_and_detected`: player is inside the projective camera polygon AND detected.
- `in_fov_detector_miss`: player is inside the projective camera polygon but missed by a
  separate synthetic detector-dropout process (NOT labeled as true visual occlusion).
- `camera_excluded_offscreen`: player has valid full-pitch ground truth strictly outside
  the projective camera polygon.
- `unknown_or_unavailable`: player has no valid full-pitch ground truth at this timestamp
  (e.g., on the bench / substituted off / source tracking gap).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .camera import points_in_polygon
from .policies import CameraFrameState

VIS_VISIBLE_DETECTED = "visible_and_detected"
VIS_IN_FOV_DETECTOR_MISS = "in_fov_detector_miss"
VIS_CAMERA_EXCLUDED = "camera_excluded_offscreen"
VIS_UNKNOWN = "unknown_or_unavailable"

VALID_VISIBILITY_CATEGORIES: tuple[str, ...] = (
    VIS_VISIBLE_DETECTED,
    VIS_IN_FOV_DETECTOR_MISS,
    VIS_CAMERA_EXCLUDED,
    VIS_UNKNOWN,
)


@dataclass(frozen=True)
class DetectorDropoutConfig:
    """Independent synthetic in-FOV detector-dropout model (Markov two-state burst process)."""

    miss_rate: float = 0.05
    mean_burst_steps: float = 3.0
    seed: int = 1001


def simulate_visibility_labels(
    positions_xy: np.ndarray,
    gt_available: np.ndarray,
    camera_states: list[CameraFrameState],
    *,
    dropout_cfg: DetectorDropoutConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify (T, N) player states into the four visibility categories.

    Args:
        positions_xy: (T, N, 2) ground-truth pitch coordinates in canonical metres.
        gt_available: (T, N) bool array indicating valid full-pitch ground truth.
        camera_states: length-T list of `CameraFrameState`.
        dropout_cfg: optional independent in-FOV synthetic detector-miss configuration.

    Returns:
        categories: (T, N) array of string category labels.
        obs_xy: (T, N, 2) float64 array where ONLY `visible_and_detected` entries contain
            coordinates and all other entries are `np.nan` (strictly hiding unobserved GT).
    """
    t_len, n_ent, dims = positions_xy.shape
    if dims != 2 or gt_available.shape != (t_len, n_ent) or len(camera_states) != t_len:
        raise ValueError("Shape mismatch in simulate_visibility_labels inputs")

    categories = np.full((t_len, n_ent), VIS_UNKNOWN, dtype=object)
    obs_xy = np.full((t_len, n_ent, 2), np.nan, dtype=np.float64)

    cfg = dropout_cfg if dropout_cfg is not None else DetectorDropoutConfig(miss_rate=0.0)
    rng = np.random.default_rng(cfg.seed)

    # Two-state Markov dropout probabilities preserving stationary `miss_rate` and `mean_burst_steps`
    p_miss = float(np.clip(cfg.miss_rate, 0.0, 0.99))
    burst = max(1.0, float(cfg.mean_burst_steps))
    p_recover = min(1.0, 1.0 / burst)
    p_enter_miss = (p_miss / max(1.0 - p_miss, 1e-6)) * p_recover if p_miss > 0.0 else 0.0
    p_enter_miss = min(1.0, p_enter_miss)

    in_miss_state = np.zeros(n_ent, dtype=bool)

    for t in range(t_len):
        avail = gt_available[t]
        # Test true unclipped camera frustum so players slightly past touchline/goal line
        # (e.g., goalkeepers inside goal mouth, throw-ins) inside the camera image remain visible.
        poly = camera_states[t].unclipped_polygon_pitch
        if np.any(avail):
            avail_idx = np.flatnonzero(avail)
            in_fov_sub = points_in_polygon(positions_xy[t, avail_idx], poly)
            in_fov = np.zeros(n_ent, dtype=bool)
            in_fov[avail_idx] = in_fov_sub
        else:
            in_fov = np.zeros(n_ent, dtype=bool)

        # Draw per-entity random numbers every step so dropout state is causal and deterministic
        u = rng.random(n_ent)
        next_miss = np.where(in_miss_state, u >= p_recover, u < p_enter_miss)
        in_miss_state = np.where(in_fov, next_miss, False)

        for i in range(n_ent):
            if not avail[i]:
                categories[t, i] = VIS_UNKNOWN
            elif not in_fov[i]:
                categories[t, i] = VIS_CAMERA_EXCLUDED
            elif p_miss > 0.0 and in_miss_state[i]:
                categories[t, i] = VIS_IN_FOV_DETECTOR_MISS
            else:
                categories[t, i] = VIS_VISIBLE_DETECTED
                obs_xy[t, i] = positions_xy[t, i]

    return categories, obs_xy


def simulate_ball_observations(
    ball_xy: np.ndarray,
    ball_available: np.ndarray,
    camera_states: list[CameraFrameState],
    *,
    dropout_cfg: DetectorDropoutConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify (T,) ball states strictly under camera visibility + optional independent detector dropout.

    CRITICAL CAUSALITY / NO-LEAKAGE INVARIANT:
    - Whenever the ball lies outside `camera_states[t].unclipped_polygon_pitch`, is unavailable in
      source tracking, or is dropped by the synthetic ball detector, `ball_obs_xy[t]` is set strictly
      to `np.nan`. Hidden off-screen ball coordinates NEVER enter any estimator.
    - Uses its own RNG stream (separate from player visibility) so `simulate_visibility_labels`
      outputs for B0–B4 remain 100% bit-for-bit unchanged.
    """
    t_len = len(ball_xy)
    if ball_xy.shape != (t_len, 2) or ball_available.shape != (t_len,) or len(camera_states) != t_len:
        raise ValueError("Shape mismatch in simulate_ball_observations inputs")

    categories = np.full(t_len, VIS_UNKNOWN, dtype=object)
    obs_xy = np.full((t_len, 2), np.nan, dtype=np.float64)

    cfg = dropout_cfg if dropout_cfg is not None else DetectorDropoutConfig(miss_rate=0.0)
    rng = np.random.default_rng(cfg.seed)

    p_miss = float(np.clip(cfg.miss_rate, 0.0, 0.99))
    burst = max(1.0, float(cfg.mean_burst_steps))
    p_recover = min(1.0, 1.0 / burst)
    p_enter_miss = (p_miss / max(1.0 - p_miss, 1e-6)) * p_recover if p_miss > 0.0 else 0.0
    p_enter_miss = min(1.0, p_enter_miss)

    in_miss = False
    for t in range(t_len):
        avail = bool(ball_available[t]) and bool(np.all(np.isfinite(ball_xy[t])))
        if not avail:
            in_miss = False
            categories[t] = VIS_UNKNOWN
            continue
        in_fov = bool(points_in_polygon(ball_xy[t], camera_states[t].unclipped_polygon_pitch))
        u = float(rng.random())
        next_miss = (u >= p_recover) if in_miss else (u < p_enter_miss)
        in_miss = next_miss if in_fov else False

        if not in_fov:
            categories[t] = VIS_CAMERA_EXCLUDED
        elif p_miss > 0.0 and in_miss:
            categories[t] = VIS_IN_FOV_DETECTOR_MISS
        else:
            categories[t] = VIS_VISIBLE_DETECTED
            obs_xy[t] = ball_xy[t]

    return categories, obs_xy
