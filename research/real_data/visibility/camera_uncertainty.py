"""Sanitized uncertain camera-geometry observations and projective inclusion probability q_t(x).

STRICT LEAKAGE & OBSERVABILITY BOUNDARY (Week 5 Audit):
- The raw simulator's `CameraFrameState` contains privileged fields (`ball_input_x_m`, `ball_input_y_m`,
  exact true `homography_pitch_to_img`, exact true `unclipped_polygon_pitch`).
- Any non-oracle Week 5 estimator MUST receive ONLY `EstimatedCameraObservation`, which strips all
  simulator ball inputs and true polygons and models realistic broadcast camera calibration error
  via a strictly causal AR(1) perturbation process over `(aim_x, aim_y, hfov, roll)`.
- Any experiment passing `noise_cfg=CAMERA_NOISE_PRESETS["exact_oracle"]` sets
  `is_exact_camera_oracle=True` explicitly so oracle-geometry diagnostics are never mistaken for
  deployable uncertain-camera results.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .camera import ProjectiveCamera
from .policies import CameraFrameState


@dataclass(frozen=True)
class CameraCalibrationNoiseConfig:
    """Causal AR(1) camera-geometry estimation error model (in physical broadcast units)."""

    preset_id: str
    description: str
    sigma_aim_m: float          # Ground-plane aim estimation std (metres)
    sigma_hfov_deg: float       # Horizontal FOV estimation std (degrees)
    sigma_roll_deg: float       # Camera roll estimation std (degrees)
    ar1_tau_s: float            # Temporal correlation time constant of calibration drift (seconds)
    boundary_sigma_u: float     # Assumed normalized image-space horizontal boundary std (half-widths)
    boundary_sigma_v: float     # Assumed normalized image-space vertical boundary std (half-heights)
    is_exact_oracle: bool = False


# Calibrated presets:
# For medium_broadcast (HFOV ~42 deg, ground half-width ~24 m at midfield),
# boundary_sigma_u = 0.08 corresponds to ~1.9 m horizontal edge uncertainty at midfield
# and widens naturally with perspective toward the far touchline.
CAMERA_NOISE_PRESETS: dict[str, CameraCalibrationNoiseConfig] = {
    "exact_oracle": CameraCalibrationNoiseConfig(
        preset_id="exact_oracle",
        description="ORACLE DIAGNOSTIC ONLY: zero camera calibration error, tiny numerical boundary width.",
        sigma_aim_m=0.0,
        sigma_hfov_deg=0.0,
        sigma_roll_deg=0.0,
        ar1_tau_s=1.0,
        boundary_sigma_u=0.02,
        boundary_sigma_v=0.02,
        is_exact_oracle=True,
    ),
    "mild": CameraCalibrationNoiseConfig(
        preset_id="mild",
        description="Mild broadcast homography error (0.75 m aim, 0.75 deg HFOV, 0.25 deg roll).",
        sigma_aim_m=0.75,
        sigma_hfov_deg=0.75,
        sigma_roll_deg=0.25,
        ar1_tau_s=2.0,
        boundary_sigma_u=0.05,
        boundary_sigma_v=0.05,
        is_exact_oracle=False,
    ),
    "realistic_primary": CameraCalibrationNoiseConfig(
        preset_id="realistic_primary",
        description="Primary uncertain estimated broadcast camera (1.5 m aim, 1.5 deg HFOV, 0.5 deg roll, AR(1) tau=2 s).",
        sigma_aim_m=1.5,
        sigma_hfov_deg=1.5,
        sigma_roll_deg=0.5,
        ar1_tau_s=2.0,
        boundary_sigma_u=0.09,
        boundary_sigma_v=0.09,
        is_exact_oracle=False,
    ),
    "severe": CameraCalibrationNoiseConfig(
        preset_id="severe",
        description="Severe broadcast homography error (3.0 m aim, 3.0 deg HFOV, 1.0 deg roll, AR(1) tau=2 s).",
        sigma_aim_m=3.0,
        sigma_hfov_deg=3.0,
        sigma_roll_deg=1.0,
        ar1_tau_s=2.0,
        boundary_sigma_u=0.16,
        boundary_sigma_v=0.16,
        is_exact_oracle=False,
    ),
    "severe_mismatched_overconfident": CameraCalibrationNoiseConfig(
        preset_id="severe_mismatched_overconfident",
        description="Mismatch stress test: 3.0 m / 3.0 deg actual camera error while filter assumes tight sigma_uv=0.015.",
        sigma_aim_m=3.0,
        sigma_hfov_deg=3.0,
        sigma_roll_deg=1.0,
        ar1_tau_s=2.0,
        boundary_sigma_u=0.015,
        boundary_sigma_v=0.015,
        is_exact_oracle=False,
    ),
}


@dataclass(frozen=True)
class EstimatedCameraObservation:
    """Strictly sanitized camera observation passed to online estimators (NO ball_input, NO true polygon)."""

    frame_id: int
    timestamp_s: float
    preset_id: str
    est_aim_x_m: float
    est_aim_y_m: float
    est_hfov_deg: float
    est_roll_deg: float
    est_homography_pitch_to_img: np.ndarray
    est_unclipped_polygon_pitch: np.ndarray
    boundary_sigma_u: float
    boundary_sigma_v: float
    is_exact_camera_oracle: bool


def simulate_estimated_camera_observations(
    true_cams: list[CameraFrameState],
    noise_cfg: CameraCalibrationNoiseConfig,
    *,
    seed: int = 5001,
) -> list[EstimatedCameraObservation]:
    """Generate strictly causal perturbed camera estimates from synthetic ground-truth camera states.

    Uses a stationary zero-mean AR(1) drift process on `(aim_x, aim_y, hfov, roll)` so calibration
    errors persist realistically across adjacent 5 Hz frames (`tau = 2.0 s`), never looking ahead.
    Falls back safely to clamped valid parameters if an extreme draw approaches the horizon.
    """
    if not true_cams:
        return []

    rng = np.random.default_rng(seed)
    # AR(1) stationary error state: [e_ax, e_ay, e_hfov, e_roll]
    sigmas = np.array(
        [noise_cfg.sigma_aim_m, noise_cfg.sigma_aim_m, noise_cfg.sigma_hfov_deg, noise_cfg.sigma_roll_deg],
        dtype=np.float64,
    )
    err = rng.normal(0.0, sigmas) if np.any(sigmas > 0.0) else np.zeros(4, dtype=np.float64)

    out: list[EstimatedCameraObservation] = []
    prev_ts = float(true_cams[0].timestamp_s)

    for k, cs in enumerate(true_cams):
        ts = float(cs.timestamp_s)
        if k > 0 and np.any(sigmas > 0.0):
            dt = max(0.0, ts - prev_ts)
            phi = math.exp(-dt / max(noise_cfg.ar1_tau_s, 1e-3))
            innov_scale = math.sqrt(max(0.0, 1.0 - phi * phi))
            err = phi * err + innov_scale * rng.normal(0.0, sigmas)
        prev_ts = ts

        if noise_cfg.is_exact_oracle or not np.any(sigmas > 0.0):
            out.append(
                EstimatedCameraObservation(
                    frame_id=cs.frame_id,
                    timestamp_s=ts,
                    preset_id=noise_cfg.preset_id,
                    est_aim_x_m=float(cs.aim_x_m),
                    est_aim_y_m=float(cs.aim_y_m),
                    est_hfov_deg=float(cs.hfov_deg),
                    est_roll_deg=0.0,
                    est_homography_pitch_to_img=cs.homography_pitch_to_img.copy(),
                    est_unclipped_polygon_pitch=cs.unclipped_polygon_pitch.copy(),
                    boundary_sigma_u=float(noise_cfg.boundary_sigma_u),
                    boundary_sigma_v=float(noise_cfg.boundary_sigma_v),
                    is_exact_camera_oracle=bool(noise_cfg.is_exact_oracle),
                )
            )
            continue

        e_ax = float(np.clip(cs.aim_x_m + err[0], 4.0, cs.pitch_length_m - 4.0))
        e_ay = float(np.clip(cs.aim_y_m + err[1], 6.0, cs.pitch_width_m - 6.0))
        e_hfov = float(np.clip(cs.hfov_deg + err[2], 18.0, 74.0))
        e_roll = float(np.clip(err[3], -3.0, 3.0))

        # Construct perturbed projective camera (with safe damping if near horizon)
        H_est = None
        poly_est = None
        for shrink in (1.0, 0.5, 0.0):
            try:
                cam = ProjectiveCamera(
                    aim_x_m=cs.aim_x_m + shrink * (e_ax - cs.aim_x_m),
                    aim_y_m=cs.aim_y_m + shrink * (e_ay - cs.aim_y_m),
                    hfov_deg=cs.hfov_deg + shrink * (e_hfov - cs.hfov_deg),
                    pitch_length_m=cs.pitch_length_m,
                    pitch_width_m=cs.pitch_width_m,
                    roll_deg=shrink * e_roll,
                )
                H_est = cam.homography_pitch_to_img()
                poly_est = cam.visible_ground_polygon(clip_to_pitch=False)
                e_ax = cam.aim_x_m
                e_ay = cam.aim_y_m
                e_hfov = cam.hfov_deg
                e_roll = cam.roll_deg
                break
            except ValueError:
                continue

        assert H_est is not None and poly_est is not None
        out.append(
            EstimatedCameraObservation(
                frame_id=cs.frame_id,
                timestamp_s=ts,
                preset_id=noise_cfg.preset_id,
                est_aim_x_m=e_ax,
                est_aim_y_m=e_ay,
                est_hfov_deg=e_hfov,
                est_roll_deg=e_roll,
                est_homography_pitch_to_img=H_est,
                est_unclipped_polygon_pitch=poly_est,
                boundary_sigma_u=float(noise_cfg.boundary_sigma_u),
                boundary_sigma_v=float(noise_cfg.boundary_sigma_v),
                is_exact_camera_oracle=False,
            )
        )
    return out


def permute_estimated_cameras_for_control(
    est_cams: list[EstimatedCameraObservation],
    *,
    seed: int = 202650,
) -> list[EstimatedCameraObservation]:
    """Negative-control helper: temporally permute estimated camera geometry while keeping timestamps intact."""
    n = len(est_cams)
    if n < 2:
        return list(est_cams)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    out: list[EstimatedCameraObservation] = []
    for k, src_idx in enumerate(perm):
        dst = est_cams[k]
        src = est_cams[int(src_idx)]
        out.append(
            EstimatedCameraObservation(
                frame_id=dst.frame_id,
                timestamp_s=dst.timestamp_s,
                preset_id=f"{src.preset_id}_shuffled_ctrl",
                est_aim_x_m=src.est_aim_x_m,
                est_aim_y_m=src.est_aim_y_m,
                est_hfov_deg=src.est_hfov_deg,
                est_roll_deg=src.est_roll_deg,
                est_homography_pitch_to_img=src.est_homography_pitch_to_img.copy(),
                est_unclipped_polygon_pitch=src.est_unclipped_polygon_pitch.copy(),
                boundary_sigma_u=src.boundary_sigma_u,
                boundary_sigma_v=src.boundary_sigma_v,
                is_exact_camera_oracle=src.is_exact_camera_oracle,
            )
        )
    return out


def shift_estimated_cameras_for_control(
    est_cams: list[EstimatedCameraObservation],
    *,
    shift_steps: int = 300,
) -> list[EstimatedCameraObservation]:
    """Negative-control helper: circularly time-shift estimated camera geometry by `shift_steps`.

    Preserves 100% of the camera trajectory's local temporal smoothness, pan/zoom autocorrelation,
    and marginal frustum geometry distribution while misaligning it with the target's current state.
    """
    n = len(est_cams)
    if n < 2:
        return list(est_cams)
    shift = int(shift_steps) % n
    if shift == 0:
        shift = max(1, n // 3)
    out: list[EstimatedCameraObservation] = []
    for k in range(n):
        dst = est_cams[k]
        src = est_cams[(k + shift) % n]
        out.append(
            EstimatedCameraObservation(
                frame_id=dst.frame_id,
                timestamp_s=dst.timestamp_s,
                preset_id=f"{src.preset_id}_circ_shift_{shift}",
                est_aim_x_m=src.est_aim_x_m,
                est_aim_y_m=src.est_aim_y_m,
                est_hfov_deg=src.est_hfov_deg,
                est_roll_deg=src.est_roll_deg,
                est_homography_pitch_to_img=src.est_homography_pitch_to_img.copy(),
                est_unclipped_polygon_pitch=src.est_unclipped_polygon_pitch.copy(),
                boundary_sigma_u=src.boundary_sigma_u,
                boundary_sigma_v=src.boundary_sigma_v,
                is_exact_camera_oracle=src.is_exact_camera_oracle,
            )
        )
    return out


def block_permute_estimated_cameras_for_control(
    est_cams: list[EstimatedCameraObservation],
    *,
    block_steps: int = 150,
    seed: int = 202652,
) -> list[EstimatedCameraObservation]:
    """Negative-control helper: randomly permute contiguous `block_steps` trajectory segments.

    Preserves within-block temporal smoothness (~30 s at 5 Hz) and exact marginal camera geometry
    while destroying temporal correspondence with current player motion.
    """
    n = len(est_cams)
    if n < 2:
        return list(est_cams)
    bs = max(1, int(block_steps))
    blocks = [list(range(s, min(s + bs, n))) for s in range(0, n, bs)]
    if len(blocks) >= 2:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(blocks))
        # Ensure at least non-identity block ordering when possible
        if np.all(order == np.arange(len(blocks))):
            order = np.roll(order, 1)
        src_indices = [idx for bi in order for idx in blocks[int(bi)]]
    else:
        src_indices = list(range(n))

    out: list[EstimatedCameraObservation] = []
    for k, src_idx in enumerate(src_indices):
        dst = est_cams[k]
        src = est_cams[src_idx]
        out.append(
            EstimatedCameraObservation(
                frame_id=dst.frame_id,
                timestamp_s=dst.timestamp_s,
                preset_id=f"{src.preset_id}_block_perm_{bs}",
                est_aim_x_m=src.est_aim_x_m,
                est_aim_y_m=src.est_aim_y_m,
                est_hfov_deg=src.est_hfov_deg,
                est_roll_deg=src.est_roll_deg,
                est_homography_pitch_to_img=src.est_homography_pitch_to_img.copy(),
                est_unclipped_polygon_pitch=src.est_unclipped_polygon_pitch.copy(),
                boundary_sigma_u=src.boundary_sigma_u,
                boundary_sigma_v=src.boundary_sigma_v,
                is_exact_camera_oracle=src.is_exact_camera_oracle,
            )
        )
    return out


def _fast_norm_cdf(z: np.ndarray) -> np.ndarray:
    """Accurate (< 1.5e-7 max error) vectorized standard normal CDF via Abramowitz-Stegun erf."""
    x = z * 0.7071067811865475  # 1 / sqrt(2)
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf_approx = sign * (1.0 - poly * np.exp(-ax * ax))
    return 0.5 * (1.0 + erf_approx)


def camera_inclusion_probability_from_homography(
    points_xy: np.ndarray,
    H_pitch_to_img: np.ndarray,
    *,
    sigma_u: float,
    sigma_v: float,
    hard_boundary: bool = False,
) -> np.ndarray:
    """Compute projective probability q_t(x) in [0, 1] that pitch points fall inside estimated image [-1, 1]^2.

    Supports arbitrary leading batch shapes: `points_xy` of shape `(..., 2)` and `H_pitch_to_img`
    either `(3, 3)` (shared) or `(B, 3, 3)` matching `points_xy` shape `(B, M, 2)`.
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    H = np.asarray(H_pitch_to_img, dtype=np.float64)

    if H.ndim == 2:
        orig_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 2)
        u_num = flat[:, 0] * H[0, 0] + flat[:, 1] * H[0, 1] + H[0, 2]
        v_num = flat[:, 0] * H[1, 0] + flat[:, 1] * H[1, 1] + H[1, 2]
        w = flat[:, 0] * H[2, 0] + flat[:, 1] * H[2, 1] + H[2, 2]
    elif H.ndim == 3:
        # pts: (B, M, 2), H: (B, 3, 3)
        orig_shape = pts.shape[:-1]
        x = pts[:, :, 0]
        y = pts[:, :, 1]
        u_num = x * H[:, 0:1, 0] + y * H[:, 0:1, 1] + H[:, 0:1, 2]
        v_num = x * H[:, 1:2, 0] + y * H[:, 1:2, 1] + H[:, 1:2, 2]
        w = x * H[:, 2:3, 0] + y * H[:, 2:3, 1] + H[:, 2:3, 2]
    else:
        raise ValueError(f"Expected H of ndim 2 or 3, got {H.ndim}")

    valid_w = w > 1e-6
    safe_w = np.where(valid_w, w, 1.0)
    u = u_num / safe_w
    v = v_num / safe_w

    if hard_boundary or (sigma_u <= 1e-6 and sigma_v <= 1e-6):
        q = np.where(valid_w & (np.abs(u) <= 1.0) & (np.abs(v) <= 1.0), 1.0, 0.0)
    else:
        su = max(float(sigma_u), 1e-4)
        sv = max(float(sigma_v), 1e-4)
        qu = _fast_norm_cdf((1.0 - u) / su) - _fast_norm_cdf((-1.0 - u) / su)
        qv = _fast_norm_cdf((1.0 - v) / sv) - _fast_norm_cdf((-1.0 - v) / sv)
        q = np.where(valid_w, np.clip(qu * qv, 0.0, 1.0), 0.0)
    return q.reshape(orig_shape)


def camera_inclusion_probability(
    points_xy: np.ndarray,
    est_cam: EstimatedCameraObservation,
    *,
    hard_boundary: bool = False,
) -> np.ndarray:
    """Convenience wrapper computing q_t(x) for one `EstimatedCameraObservation`."""
    return camera_inclusion_probability_from_homography(
        points_xy,
        est_cam.est_homography_pitch_to_img,
        sigma_u=est_cam.boundary_sigma_u,
        sigma_v=est_cam.boundary_sigma_v,
        hard_boundary=hard_boundary,
    )
