"""Causal synthetic broadcast-camera policies (first-order lag, dead-zone, smooth zoom, jitter).

IMPORTANT EPISTEMIC BOUNDARY:
- These camera policies are **synthetic**, parameterized to produce realistic pan/zoom lag
  and visible-player counts bounded weakly by local SoccerNet `SNGS-021` visible-player spans.
- They are NOT physically calibrated to real stadium broadcast cameras.
- Camera motion is driven by full-pitch tracking ball positions strictly causally (`<= t`);
  those oracle ball inputs belong ONLY to the synthetic camera generator, never to the
  off-screen estimator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np

from .camera import ProjectiveCamera, polygon_area


@dataclass(frozen=True)
class CameraPolicyConfig:
    policy_id: str
    description: str
    hfov_min_deg: float
    hfov_max_deg: float
    hfov_default_deg: float
    tau_pan_s: float
    tau_zoom_s: float
    dead_zone_m: float
    aim_jitter_std_m: float
    zoom_jitter_std_deg: float
    cam_height_m: float = 36.0
    cam_sideline_offset_m: float = 26.0
    aspect_ratio: float = 16.0 / 9.0
    box_zoom_margin_x_m: float = 22.0
    aim_y_clamp_margin_m: float = 10.0
    aim_x_clamp_margin_m: float = 8.0


DEFAULT_CAMERA_POLICIES: dict[str, CameraPolicyConfig] = {
    "tight_follow": CameraPolicyConfig(
        policy_id="tight_follow",
        description="Synthetic tight ball-following broadcast policy (high off-screen fraction).",
        hfov_min_deg=26.0,
        hfov_max_deg=36.0,
        hfov_default_deg=31.0,
        tau_pan_s=0.35,
        tau_zoom_s=0.90,
        dead_zone_m=2.0,
        aim_jitter_std_m=0.15,
        zoom_jitter_std_deg=0.10,
    ),
    "medium_broadcast": CameraPolicyConfig(
        policy_id="medium_broadcast",
        description="Synthetic medium broadcast policy (visible player count bounded weakly by SNGS-021).",
        hfov_min_deg=36.0,
        hfov_max_deg=48.0,
        hfov_default_deg=42.0,
        tau_pan_s=0.50,
        tau_zoom_s=1.20,
        dead_zone_m=3.0,
        aim_jitter_std_m=0.20,
        zoom_jitter_std_deg=0.15,
    ),
    "wide_tactical": CameraPolicyConfig(
        policy_id="wide_tactical",
        description="Synthetic wide tactical camera policy (broad pitch coverage).",
        hfov_min_deg=52.0,
        hfov_max_deg=64.0,
        hfov_default_deg=58.0,
        tau_pan_s=0.60,
        tau_zoom_s=1.50,
        dead_zone_m=4.0,
        aim_jitter_std_m=0.15,
        zoom_jitter_std_deg=0.10,
    ),
    "high_lag_broadcast": CameraPolicyConfig(
        policy_id="high_lag_broadcast",
        description="Synthetic broadcast policy with increased pan/zoom lag and camera jitter.",
        hfov_min_deg=34.0,
        hfov_max_deg=46.0,
        hfov_default_deg=40.0,
        tau_pan_s=1.20,
        tau_zoom_s=2.20,
        dead_zone_m=5.0,
        aim_jitter_std_m=0.35,
        zoom_jitter_std_deg=0.25,
    ),
}


@dataclass
class CameraFrameState:
    frame_id: int
    timestamp_s: float
    policy_id: str
    seed: int
    aim_x_m: float
    aim_y_m: float
    hfov_deg: float
    ball_input_x_m: float | None
    ball_input_y_m: float | None
    homography_pitch_to_img: np.ndarray
    visible_polygon_pitch: np.ndarray
    unclipped_polygon_pitch: np.ndarray
    visible_area_m2: float
    pitch_length_m: float
    pitch_width_m: float

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "frame_id": self.frame_id,
            "timestamp_s": round(self.timestamp_s, 4),
            "policy_id": self.policy_id,
            "seed": self.seed,
            "aim_x_m": round(self.aim_x_m, 4),
            "aim_y_m": round(self.aim_y_m, 4),
            "hfov_deg": round(self.hfov_deg, 4),
            "ball_input_x_m": None if self.ball_input_x_m is None else round(self.ball_input_x_m, 4),
            "ball_input_y_m": None if self.ball_input_y_m is None else round(self.ball_input_y_m, 4),
            "visible_area_m2": round(self.visible_area_m2, 2),
            "visible_polygon_pitch": [[round(float(x), 3), round(float(y), 3)] for x, y in self.visible_polygon_pitch],
            "homography_pitch_to_img": [[round(float(v), 7) for v in row] for row in self.homography_pitch_to_img],
        }


def simulate_camera_trajectory(
    frame_ids: np.ndarray,
    timestamps_s: np.ndarray,
    ball_xy: np.ndarray,
    ball_observed: np.ndarray,
    policy: CameraPolicyConfig,
    *,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    seed: int = 42,
    emit_indices: np.ndarray | None = None,
) -> list[CameraFrameState]:
    """Causally simulate per-frame projective broadcast camera states from ball observations.

    Strictly causal: state at index `k` depends ONLY on `ball_xy[:k+1]`, `ball_observed[:k+1]`,
    `timestamps_s[:k+1]`, and the deterministic RNG draws up to `k`.

    If `emit_indices` is provided, the 25 Hz causal pan/zoom/jitter dynamics still advance on
    every step `0..n-1` identically, while homography/polygon construction is emitted only at
    the requested indices (bit-for-bit identical to slicing the full trajectory).
    """
    n = len(frame_ids)
    if not (len(timestamps_s) == len(ball_xy) == len(ball_observed) == n):
        raise ValueError("Input arrays must have equal length")
    if n == 0:
        return []

    emit_set = None if emit_indices is None else set(int(i) for i in emit_indices)
    rng = np.random.default_rng(seed)

    # Initialize aim causally at first observed ball if index 0 is observed, else pitch center
    if bool(ball_observed[0]) and np.all(np.isfinite(ball_xy[0])):
        aim_x = float(np.clip(ball_xy[0, 0], policy.aim_x_clamp_margin_m, pitch_length_m - policy.aim_x_clamp_margin_m))
        aim_y = float(np.clip(ball_xy[0, 1], policy.aim_y_clamp_margin_m, pitch_width_m - policy.aim_y_clamp_margin_m))
    else:
        aim_x = pitch_length_m / 2.0
        aim_y = pitch_width_m / 2.0
    hfov = float(policy.hfov_default_deg)

    states: list[CameraFrameState] = []
    cam_x = pitch_length_m / 2.0
    cam_y = pitch_width_m + policy.cam_sideline_offset_m

    for k in range(n):
        t = float(timestamps_s[k])
        dt = max(0.0, t - float(timestamps_s[k - 1])) if k > 0 else 0.0
        b_obs = bool(ball_observed[k]) and np.all(np.isfinite(ball_xy[k]))
        bx = float(ball_xy[k, 0]) if b_obs else None
        by = float(ball_xy[k, 1]) if b_obs else None

        # Causal first-order lag update
        if k > 0 and dt > 0.0:
            alpha_pan = 1.0 - math.exp(-dt / max(policy.tau_pan_s, 1e-4))
            alpha_zoom = 1.0 - math.exp(-dt / max(policy.tau_zoom_s, 1e-4))
            if bx is not None and by is not None:
                dx = bx - aim_x
                dy = by - aim_y
                dist = math.hypot(dx, dy)
                if dist > policy.dead_zone_m:
                    scale = (dist - policy.dead_zone_m) / dist
                    target_x = aim_x + dx * scale
                    target_y = aim_y + dy * scale
                else:
                    target_x, target_y = aim_x, aim_y

                # Smooth zoom: tighten near either penalty box, relax in midfield
                dist_to_goal_line = min(max(bx, 0.0), max(pitch_length_m - bx, 0.0))
                if dist_to_goal_line <= policy.box_zoom_margin_x_m:
                    frac = dist_to_goal_line / max(policy.box_zoom_margin_x_m, 1e-6)
                    target_hfov = policy.hfov_min_deg + frac * (policy.hfov_default_deg - policy.hfov_min_deg)
                else:
                    # Slight widening in open midfield
                    mid_frac = min(1.0, (dist_to_goal_line - policy.box_zoom_margin_x_m) / (pitch_length_m / 2.0 - policy.box_zoom_margin_x_m))
                    target_hfov = policy.hfov_default_deg + 0.5 * mid_frac * (policy.hfov_max_deg - policy.hfov_default_deg)
            else:
                target_x, target_y = aim_x, aim_y
                target_hfov = policy.hfov_default_deg

            aim_x = aim_x + alpha_pan * (target_x - aim_x)
            aim_y = aim_y + alpha_pan * (target_y - aim_y)
            hfov = hfov + alpha_zoom * (target_hfov - hfov)

        # Deterministic per-step camera jitter (drawn every step to keep RNG alignment causal)
        jx = float(rng.normal(0.0, policy.aim_jitter_std_m)) if policy.aim_jitter_std_m > 0 else 0.0
        jy = float(rng.normal(0.0, policy.aim_jitter_std_m)) if policy.aim_jitter_std_m > 0 else 0.0
        jf = float(rng.normal(0.0, policy.zoom_jitter_std_deg)) if policy.zoom_jitter_std_deg > 0 else 0.0

        eff_aim_x = float(np.clip(aim_x + jx, policy.aim_x_clamp_margin_m, pitch_length_m - policy.aim_x_clamp_margin_m))
        eff_aim_y = float(np.clip(aim_y + jy, policy.aim_y_clamp_margin_m, pitch_width_m - policy.aim_y_clamp_margin_m))
        eff_hfov = float(np.clip(hfov + jf, policy.hfov_min_deg, policy.hfov_max_deg))

        if emit_set is not None and k not in emit_set:
            continue

        cam = ProjectiveCamera(
            aim_x_m=eff_aim_x,
            aim_y_m=eff_aim_y,
            hfov_deg=eff_hfov,
            pitch_length_m=pitch_length_m,
            pitch_width_m=pitch_width_m,
            cam_x_m=cam_x,
            cam_y_m=cam_y,
            cam_height_m=policy.cam_height_m,
            aspect_ratio=policy.aspect_ratio,
        )
        H = cam.homography_pitch_to_img()
        poly_unclipped = cam.visible_ground_polygon(clip_to_pitch=False)
        poly = cam.visible_ground_polygon(clip_to_pitch=True)
        area = polygon_area(poly)

        states.append(
            CameraFrameState(
                frame_id=int(frame_ids[k]),
                timestamp_s=t,
                policy_id=policy.policy_id,
                seed=seed,
                aim_x_m=eff_aim_x,
                aim_y_m=eff_aim_y,
                hfov_deg=eff_hfov,
                ball_input_x_m=bx,
                ball_input_y_m=by,
                homography_pitch_to_img=H,
                visible_polygon_pitch=poly,
                unclipped_polygon_pitch=poly_unclipped,
                visible_area_m2=area,
                pitch_length_m=pitch_length_m,
                pitch_width_m=pitch_width_m,
            )
        )

    return states


def policy_to_dict(policy: CameraPolicyConfig) -> dict[str, object]:
    return asdict(policy)
