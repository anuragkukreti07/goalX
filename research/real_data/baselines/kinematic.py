"""Training-free causal kinematic baseline ladder (B0–B4) with explicit uncertainty.

Methods:
- B0 (`observation_only_abstain`): returns observed coordinate when visible; abstains otherwise.
- B1 (`last_observed`): holds last observed position with isotropic diffusion variance growing with age.
- B2 (`windowed_damped_cv`): causal weighted-OLS velocity over trailing window `W` with exponential
  damping, speed/acceleration clamps, and analytical age-growing uncertainty.
- B3 (`ou_kalman`): exact continuous-time Ornstein-Uhlenbeck velocity state-space Kalman filter
  (`dp = v dt`, `dv = -theta v dt + sigma_a dW`) with closed-form variable-dt transition `F(dt)`
  and exact integrated covariance `Q(dt)`.
- B4 (`ou_kalman_fov_complement`): B3 predictive Gaussian conditioned on the feasible off-screen
  region `Pitch \\ V_t` via deterministic importance-weighted particles, applied ONLY to
  `camera_excluded_offscreen` states (never to `in_fov_detector_miss`). Preserves multimodality.

STRICT CAUSALITY:
- Every predictor consumes ONLY `obs_xy[t]` (which is `NaN` whenever unobserved) and past
  observations `<= t`. Full-pitch ground truth is never passed to any baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .contract import CausalProvenance, PredictionRecord
from visibility.camera import points_in_polygon
from visibility.policies import CameraFrameState
from visibility.visibility_sim import VIS_CAMERA_EXCLUDED, VIS_VISIBLE_DETECTED


def _sym_psd(cov: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    if cov.shape == (2, 2):
        a = float(cov[0, 0])
        b = 0.5 * float(cov[0, 1] + cov[1, 0])
        c = float(cov[1, 1])
        if a >= floor and c >= floor and (a * c - b * b) >= floor * floor:
            return np.array([[a, b], [b, c]], dtype=np.float64)
    c_mat = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(c_mat)
    vals = np.maximum(vals, floor)
    return (vecs * vals) @ vecs.T


def _log_mvnorm_pdf(pts: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Vectorized 2D multivariate normal log-density for (M, 2) points."""
    c = _sym_psd(cov, floor=1e-6)
    diff = pts - mean[None, :]
    det = float(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0])
    inv_c = np.array([[c[1, 1], -c[0, 1]], [-c[1, 0], c[0, 0]]], dtype=np.float64) / det
    maha = np.einsum("ij,jk,ik->i", diff, inv_c, diff)
    return -math.log(2.0 * math.pi) - 0.5 * math.log(det) - 0.5 * maha


def ou_discrete_matrices(dt: float, theta: float, sigma_a: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form discrete transition F(dt) and covariance Q(dt) for 2D OU-velocity SDE.

    Continuous-time SDE per axis:
        dp = v dt
        dv = -theta v dt + sigma_a dW_t,   theta > 0, sigma_a > 0
    State vector: [px, py, vx, vy]^T.
    """
    if dt <= 0.0:
        return np.eye(4, dtype=np.float64), np.zeros((4, 4), dtype=np.float64)
    if theta <= 1e-6:
        # Smooth limit as theta -> 0 (integrated white-noise acceleration / constant-velocity)
        b = dt
        c = 1.0
        q_vv = (sigma_a ** 2) * dt
        q_pv = 0.5 * (sigma_a ** 2) * (dt ** 2)
        q_pp = (1.0 / 3.0) * (sigma_a ** 2) * (dt ** 3)
    else:
        e1 = math.exp(-theta * dt)
        e2 = math.exp(-2.0 * theta * dt)
        b = (1.0 - e1) / theta
        c = e1
        s2 = sigma_a ** 2
        q_vv = (s2 / (2.0 * theta)) * (1.0 - e2)
        q_pv = (s2 / (2.0 * theta * theta)) * ((1.0 - e1) ** 2)
        # Use numerically stable Taylor expansion for very small theta * dt
        td = theta * dt
        if td < 1e-3:
            q_pp = (s2 / 3.0) * (dt ** 3) * (1.0 - 0.75 * td + 0.35 * td * td)
        else:
            q_pp = (s2 / (theta ** 3)) * (td - 1.5 + 2.0 * e1 - 0.5 * e2)
        q_pp = max(q_pp, 1e-12)

    F = np.array(
        [
            [1.0, 0.0, b, 0.0],
            [0.0, 1.0, 0.0, b],
            [0.0, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, c],
        ],
        dtype=np.float64,
    )
    Q = np.array(
        [
            [q_pp, 0.0, q_pv, 0.0],
            [0.0, q_pp, 0.0, q_pv],
            [q_pv, 0.0, q_vv, 0.0],
            [0.0, q_pv, 0.0, q_vv],
        ],
        dtype=np.float64,
    )
    return F, Q


@dataclass(frozen=True)
class B1Config:
    diffusivity_m2ps: float = 3.0
    obs_sigma_m: float = 0.25


@dataclass(frozen=True)
class B2Config:
    window_s: float = 0.8
    damping_gamma: float = 0.6
    max_speed_mps: float = 11.0
    max_accel_mps2: float = 6.0
    obs_sigma_m: float = 0.25
    vel_sigma_mps: float = 1.5
    q_pos_m2ps2: float = 1.2


@dataclass(frozen=True)
class B3Config:
    theta: float = 0.7
    sigma_a: float = 3.5
    sigma_meas: float = 0.35
    init_vel_std_mps: float = 4.0


@dataclass(frozen=True)
class B4Config:
    b3: B3Config = B3Config()
    n_particles: int = 256
    proposal_inflation: float = 2.5
    # Pre-existing GoalX Week 1 stadium run-off perimeter (+/- 5.0 m around [0, L] x [0, W])
    pitch_margin_m: float = 5.0
    max_sampling_attempts: int = 4
    grid_fallback_step_m: float = 1.0
    seed: int = 4242


B4_METHOD_ID = "B4_oracle_conditioned_fov_ablation"


class FeasibleRegionUnavailableError(ValueError):
    """Raised when no feasible point in `Support \\ V_t` is resolved at configured sampling/grid resolution."""


@dataclass(frozen=True)
class _ConditioningResult:
    """Internal result + path telemetry for FOV-complement conditioning."""

    mean_xy: np.ndarray
    cov_xy: np.ndarray
    samples_xy: np.ndarray
    sample_weights: np.ndarray
    sampling_path: str  # "importance_sampling" | "deterministic_grid_fallback"
    stochastic_feasible_count: int
    grid_feasible_count: int
    grid_step_used_m: float | None


def _make_abstained(
    *,
    match_id: str,
    period: int,
    frame_id: int,
    timestamp_s: float,
    entity_id: str,
    horizon_s: float,
    evidence_age_s: float | None,
    visibility_category: str,
    method_id: str,
    config_id: str,
    provenance: CausalProvenance,
    uses_oracle_vis: bool = False,
    distribution_type: str = "none",
    support_margin_m: float | None = None,
    abstention_reason: str | None = None,
) -> PredictionRecord:
    return PredictionRecord(
        match_id=match_id,
        period=period,
        frame_id=frame_id,
        timestamp_s=timestamp_s,
        entity_id=entity_id,
        horizon_s=horizon_s,
        evidence_age_s=evidence_age_s,
        visibility_category=visibility_category,
        method_id=method_id,
        config_id=config_id,
        abstained=True,
        mean_xy=None,
        cov_xy=None,
        samples_xy=None,
        sample_weights=None,
        provenance=provenance,
        existence_assumed=True,
        uses_oracle_visibility_category=uses_oracle_vis,
        distribution_type=distribution_type,
        support_margin_m=support_margin_m,
        abstention_reason=abstention_reason,
    )


def run_b0_abstain(
    *,
    match_id: str,
    period: int,
    entity_id: str,
    frame_ids: np.ndarray,
    timestamps_s: np.ndarray,
    obs_xy: np.ndarray,
    visibility_categories: np.ndarray,
    obs_sigma_m: float = 0.25,
) -> list[PredictionRecord]:
    """B0: Observation-only / abstention baseline."""
    out: list[PredictionRecord] = []
    first_obs_fid: int | None = None
    last_obs_fid: int | None = None
    last_obs_ts: float | None = None
    obs_count = 0
    unobs_start_ts: float | None = None
    obs_cov = np.eye(2, dtype=np.float64) * (obs_sigma_m ** 2)

    for t in range(len(frame_ids)):
        fid = int(frame_ids[t])
        ts = float(timestamps_s[t])
        vis = str(visibility_categories[t])
        is_obs = bool(np.all(np.isfinite(obs_xy[t])))
        if is_obs:
            obs_count += 1
            if first_obs_fid is None:
                first_obs_fid = fid
            last_obs_fid = fid
            last_obs_ts = ts
            unobs_start_ts = None
            prov = CausalProvenance(obs_count, first_obs_fid, last_obs_fid, last_obs_ts)
            out.append(
                PredictionRecord(
                    match_id=match_id,
                    period=period,
                    frame_id=fid,
                    timestamp_s=ts,
                    entity_id=entity_id,
                    horizon_s=0.0,
                    evidence_age_s=0.0,
                    visibility_category=vis,
                    method_id="B0_abstain",
                    config_id=f"obs_sigma={obs_sigma_m}",
                    abstained=False,
                    mean_xy=obs_xy[t].astype(np.float64).copy(),
                    cov_xy=obs_cov.copy(),
                    samples_xy=None,
                    sample_weights=None,
                    provenance=prov,
                    distribution_type="gaussian",
                )
            )
        else:
            if unobs_start_ts is None:
                unobs_start_ts = ts
            age = (ts - last_obs_ts) if last_obs_ts is not None else None
            horizon = (ts - last_obs_ts) if last_obs_ts is not None else (ts - unobs_start_ts)
            prov = CausalProvenance(obs_count, first_obs_fid, last_obs_fid, last_obs_ts)
            out.append(
                _make_abstained(
                    match_id=match_id,
                    period=period,
                    frame_id=fid,
                    timestamp_s=ts,
                    entity_id=entity_id,
                    horizon_s=horizon,
                    evidence_age_s=age,
                    visibility_category=vis,
                    method_id="B0_abstain",
                    config_id=f"obs_sigma={obs_sigma_m}",
                    provenance=prov,
                )
            )
    return out


def run_b1_last_observed(
    *,
    match_id: str,
    period: int,
    entity_id: str,
    frame_ids: np.ndarray,
    timestamps_s: np.ndarray,
    obs_xy: np.ndarray,
    visibility_categories: np.ndarray,
    cfg: B1Config = B1Config(),
    emit_mask: np.ndarray | None = None,
) -> list[PredictionRecord]:
    """B1: Last observed position with age-propagated isotropic diffusion uncertainty."""
    out: list[PredictionRecord] = []
    first_obs_fid: int | None = None
    last_obs_fid: int | None = None
    last_obs_ts: float | None = None
    last_pos: np.ndarray | None = None
    obs_count = 0
    cfg_id = f"D={cfg.diffusivity_m2ps},s={cfg.obs_sigma_m}"

    for t in range(len(frame_ids)):
        fid = int(frame_ids[t])
        ts = float(timestamps_s[t])
        is_obs = bool(np.all(np.isfinite(obs_xy[t])))

        if is_obs:
            obs_count += 1
            if first_obs_fid is None:
                first_obs_fid = fid
            last_obs_fid = fid
            last_obs_ts = ts
            last_pos = obs_xy[t].astype(np.float64).copy()

        if emit_mask is not None and not bool(emit_mask[t]):
            continue

        vis = str(visibility_categories[t])
        prov = CausalProvenance(obs_count, first_obs_fid, last_obs_fid, last_obs_ts)
        if last_pos is None or last_obs_ts is None:
            out.append(
                _make_abstained(
                    match_id=match_id,
                    period=period,
                    frame_id=fid,
                    timestamp_s=ts,
                    entity_id=entity_id,
                    horizon_s=0.0,
                    evidence_age_s=None,
                    visibility_category=vis,
                    method_id="B1_last_observed",
                    config_id=cfg_id,
                    provenance=prov,
                )
            )
            continue

        age = max(0.0, ts - last_obs_ts)
        var = (cfg.obs_sigma_m ** 2) + 2.0 * cfg.diffusivity_m2ps * age
        cov = np.eye(2, dtype=np.float64) * var
        out.append(
            PredictionRecord(
                match_id=match_id,
                period=period,
                frame_id=fid,
                timestamp_s=ts,
                entity_id=entity_id,
                horizon_s=age,
                evidence_age_s=age,
                visibility_category=vis,
                method_id="B1_last_observed",
                config_id=cfg_id,
                abstained=False,
                mean_xy=last_pos.copy(),
                cov_xy=cov,
                samples_xy=None,
                sample_weights=None,
                provenance=prov,
                distribution_type="gaussian",
            )
        )
    return out


def _estimate_windowed_velocity(
    hist_t: list[float],
    hist_xy: list[np.ndarray],
    window_s: float,
    max_speed_mps: float,
    max_accel_mps2: float,
    prev_vel: np.ndarray | None,
    dt_since_prev_vel: float | None,
) -> np.ndarray:
    """Weighted causal OLS velocity over trailing observations within `window_s`."""
    n_h = len(hist_t)
    if n_h < 2:
        return np.zeros(2, dtype=np.float64)
    t_end = hist_t[n_h - 1]
    idx = n_h - 1
    while idx > 0 and (t_end - hist_t[idx - 1]) <= window_s + 1e-9:
        # Trim before any internal gap > 1.0 s so stale pre-gap observations do not corrupt exit velocity
        if (hist_t[idx] - hist_t[idx - 1]) > 1.0:
            break
        idx -= 1
    if (n_h - idx) < 2 or (t_end - hist_t[idx]) < 1e-6:
        return np.zeros(2, dtype=np.float64)

    inv_tau = 1.0 / max(window_s * 0.5, 0.15)
    w_sum = 0.0
    wt_sum = 0.0
    wx_sum = 0.0
    wy_sum = 0.0
    ws: list[float] = []
    trs: list[float] = []
    for k in range(idx, n_h):
        tr = hist_t[k] - t_end
        w = math.exp(tr * inv_tau)
        ws.append(w)
        trs.append(tr)
        w_sum += w
        wt_sum += w * tr
        pt = hist_xy[k]
        wx_sum += w * float(pt[0])
        wy_sum += w * float(pt[1])

    t_bar = wt_sum / w_sum
    px_bar = wx_sum / w_sum
    py_bar = wy_sum / w_sum
    denom = 0.0
    num_x = 0.0
    num_y = 0.0
    for j, k in enumerate(range(idx, n_h)):
        dt_c = trs[j] - t_bar
        wdt = ws[j] * dt_c
        denom += wdt * dt_c
        pt = hist_xy[k]
        num_x += wdt * (float(pt[0]) - px_bar)
        num_y += wdt * (float(pt[1]) - py_bar)
    if denom < 1e-9:
        return np.zeros(2, dtype=np.float64)

    vx = num_x / denom
    vy = num_y / denom

    # Acceleration clamp relative to previous estimated velocity
    if prev_vel is not None and dt_since_prev_vel is not None and 0.0 < dt_since_prev_vel <= 1.0:
        dvx = vx - float(prev_vel[0])
        dvy = vy - float(prev_vel[1])
        dv_norm = math.hypot(dvx, dvy)
        max_dv = max_accel_mps2 * dt_since_prev_vel
        if dv_norm > max_dv and dv_norm > 1e-9:
            sc = max_dv / dv_norm
            vx = float(prev_vel[0]) + dvx * sc
            vy = float(prev_vel[1]) + dvy * sc

    spd = math.hypot(vx, vy)
    if spd > max_speed_mps and spd > 1e-9:
        sc = max_speed_mps / spd
        vx *= sc
        vy *= sc
    return np.array([vx, vy], dtype=np.float64)


def run_b2_windowed_damped_cv(
    *,
    match_id: str,
    period: int,
    entity_id: str,
    frame_ids: np.ndarray,
    timestamps_s: np.ndarray,
    obs_xy: np.ndarray,
    visibility_categories: np.ndarray,
    cfg: B2Config = B2Config(),
    emit_mask: np.ndarray | None = None,
) -> list[PredictionRecord]:
    """B2: Causal windowed damped constant-velocity baseline with growing uncertainty."""
    out: list[PredictionRecord] = []
    hist_t: list[float] = []
    hist_xy: list[np.ndarray] = []
    first_obs_fid: int | None = None
    last_obs_fid: int | None = None
    last_obs_ts: float | None = None
    last_vel = np.zeros(2, dtype=np.float64)
    last_vel_ts: float | None = None
    cfg_id = f"W={cfg.window_s},g={cfg.damping_gamma},q={cfg.q_pos_m2ps2}"

    for t in range(len(frame_ids)):
        fid = int(frame_ids[t])
        ts = float(timestamps_s[t])
        is_obs = bool(np.all(np.isfinite(obs_xy[t])))

        if is_obs:
            pt = obs_xy[t].astype(np.float64).copy()
            hist_t.append(ts)
            hist_xy.append(pt)
            # Keep bounded trailing buffer
            while len(hist_t) > 2 and (ts - hist_t[0]) > max(cfg.window_s * 3.0, 2.0):
                hist_t.pop(0)
                hist_xy.pop(0)
            if first_obs_fid is None:
                first_obs_fid = fid
            dt_v = (ts - last_vel_ts) if last_vel_ts is not None else None
            last_vel = _estimate_windowed_velocity(
                hist_t,
                hist_xy,
                cfg.window_s,
                cfg.max_speed_mps,
                cfg.max_accel_mps2,
                last_vel if last_vel_ts is not None else None,
                dt_v,
            )
            last_vel_ts = ts
            last_obs_fid = fid
            last_obs_ts = ts

        if emit_mask is not None and not bool(emit_mask[t]):
            continue

        vis = str(visibility_categories[t])
        prov = CausalProvenance(len(hist_t), first_obs_fid, last_obs_fid, last_obs_ts)
        if last_obs_ts is None or not hist_xy:
            out.append(
                _make_abstained(
                    match_id=match_id,
                    period=period,
                    frame_id=fid,
                    timestamp_s=ts,
                    entity_id=entity_id,
                    horizon_s=0.0,
                    evidence_age_s=None,
                    visibility_category=vis,
                    method_id="B2_windowed_damped_cv",
                    config_id=cfg_id,
                    provenance=prov,
                )
            )
            continue

        age = max(0.0, ts - last_obs_ts)
        if cfg.damping_gamma > 1e-6:
            psi = (1.0 - math.exp(-cfg.damping_gamma * age)) / cfg.damping_gamma
        else:
            psi = age
        mean = hist_xy[-1] + last_vel * psi
        var = (cfg.obs_sigma_m ** 2) + ((cfg.vel_sigma_mps * psi) ** 2) + cfg.q_pos_m2ps2 * (age ** 2)
        cov = np.eye(2, dtype=np.float64) * var

        out.append(
            PredictionRecord(
                match_id=match_id,
                period=period,
                frame_id=fid,
                timestamp_s=ts,
                entity_id=entity_id,
                horizon_s=age,
                evidence_age_s=age,
                visibility_category=vis,
                method_id="B2_windowed_damped_cv",
                config_id=cfg_id,
                abstained=False,
                mean_xy=mean,
                cov_xy=cov,
                samples_xy=None,
                sample_weights=None,
                provenance=prov,
                distribution_type="gaussian",
            )
        )
    return out


def run_b3_ou_kalman(
    *,
    match_id: str,
    period: int,
    entity_id: str,
    frame_ids: np.ndarray,
    timestamps_s: np.ndarray,
    obs_xy: np.ndarray,
    visibility_categories: np.ndarray,
    cfg: B3Config = B3Config(),
    emit_mask: np.ndarray | None = None,
) -> list[PredictionRecord]:
    """B3: Exact Ornstein-Uhlenbeck velocity state-space Kalman filter (non-oracle).

    Uses the exact decoupled 1D-per-axis analytical representation of the isotropic 2D OU-velocity
    Kalman filter (`F_x = F_y`, `Q_x = Q_y`, `R = sigma_meas^2 I_2`), which is algebraically
    identical to the 4x4 Joseph-form formulation while avoiding redundant 4x4 matrix overhead.
    """
    out: list[PredictionRecord] = []
    px = py = vx = vy = 0.0
    p_pp = p_pv = p_vv = 0.0
    initialized = False
    prev_ts: float | None = None
    first_obs_fid: int | None = None
    last_obs_fid: int | None = None
    last_obs_ts: float | None = None
    obs_count = 0
    cfg_id = f"th={cfg.theta},sa={cfg.sigma_a},sm={cfg.sigma_meas}"
    fq_cache: dict[float, tuple[float, float, float, float, float]] = {}
    r_var = cfg.sigma_meas ** 2
    init_v_var = cfg.init_vel_std_mps ** 2

    for t in range(len(frame_ids)):
        fid = int(frame_ids[t])
        ts = float(timestamps_s[t])
        ox = float(obs_xy[t, 0])
        oy = float(obs_xy[t, 1])
        is_obs = math.isfinite(ox) and math.isfinite(oy)

        if initialized and prev_ts is not None:
            dt = max(0.0, ts - prev_ts)
            if dt > 0.0:
                dt_key = round(dt, 6)
                fq = fq_cache.get(dt_key)
                if fq is None:
                    F_mat, Q_mat = ou_discrete_matrices(dt, cfg.theta, cfg.sigma_a)
                    fq = (
                        float(F_mat[0, 2]),
                        float(F_mat[2, 2]),
                        float(Q_mat[0, 0]),
                        float(Q_mat[0, 2]),
                        float(Q_mat[2, 2]),
                    )
                    fq_cache[dt_key] = fq
                b, c, q_pp, q_pv, q_vv = fq
                px = px + b * vx
                py = py + b * vy
                vx = c * vx
                vy = c * vy
                # Exact 2x2 F P F^T + Q per decoupled axis
                np_pp = p_pp + 2.0 * b * p_pv + (b * b) * p_vv + q_pp
                np_pv = c * (p_pv + b * p_vv) + q_pv
                np_vv = (c * c) * p_vv + q_vv
                p_pp, p_pv, p_vv = np_pp, np_pv, np_vv

        if is_obs:
            obs_count += 1
            if first_obs_fid is None:
                first_obs_fid = fid
            if not initialized:
                px, py, vx, vy = ox, oy, 0.0, 0.0
                p_pp, p_pv, p_vv = r_var, 0.0, init_v_var
                initialized = True
            else:
                # Exact Joseph-form 1D-per-axis Kalman update: (I - K H) P (I - K H)^T + K R K^T
                s_val = p_pp + r_var
                k_p = p_pp / s_val
                k_v = p_pv / s_val
                inn_x = ox - px
                inn_y = oy - py
                px += k_p * inn_x
                py += k_p * inn_y
                vx += k_v * inn_x
                vy += k_v * inn_y

                a = 1.0 - k_p
                # (I - KH) = [[a, 0], [-k_v, 1]]
                np_pp = (a * a) * p_pp + (k_p * k_p) * r_var
                np_pv = a * (p_pv - k_v * p_pp) + k_p * k_v * r_var
                np_vv = (k_v * k_v) * p_pp - 2.0 * k_v * p_pv + p_vv + (k_v * k_v) * r_var
                p_pp, p_pv, p_vv = max(np_pp, 1e-9), np_pv, max(np_vv, 1e-9)
            last_obs_fid = fid
            last_obs_ts = ts

        prev_ts = ts
        if emit_mask is not None and not bool(emit_mask[t]):
            continue

        vis = str(visibility_categories[t])
        prov = CausalProvenance(obs_count, first_obs_fid, last_obs_fid, last_obs_ts)
        if not initialized or last_obs_ts is None:
            out.append(
                _make_abstained(
                    match_id=match_id,
                    period=period,
                    frame_id=fid,
                    timestamp_s=ts,
                    entity_id=entity_id,
                    horizon_s=0.0,
                    evidence_age_s=None,
                    visibility_category=vis,
                    method_id="B3_ou_kalman",
                    config_id=cfg_id,
                    provenance=prov,
                    abstention_reason="cold_start_no_prior_observation",
                )
            )
            continue

        age = max(0.0, ts - last_obs_ts)
        var_pos = max(p_pp, 1e-6)
        out.append(
            PredictionRecord(
                match_id=match_id,
                period=period,
                frame_id=fid,
                timestamp_s=ts,
                entity_id=entity_id,
                horizon_s=age,
                evidence_age_s=age,
                visibility_category=vis,
                method_id="B3_ou_kalman",
                config_id=cfg_id,
                abstained=False,
                mean_xy=np.array([px, py], dtype=np.float64),
                cov_xy=np.array([[var_pos, 0.0], [0.0, var_pos]], dtype=np.float64),
                samples_xy=None,
                sample_weights=None,
                provenance=prov,
                uses_oracle_visibility_category=False,
                distribution_type="gaussian",
            )
        )
    return out


def _condition_gaussian_on_fov_complement_detailed(
    mean_xy: np.ndarray,
    cov_xy: np.ndarray,
    visible_polygon: np.ndarray,
    *,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    pitch_margin_m: float = 5.0,
    n_particles: int = 256,
    proposal_inflation: float = 2.5,
    max_attempts: int = 4,
    grid_fallback_step_m: float = 1.0,
    rng: np.random.Generator,
) -> _ConditioningResult:
    """Internal implementation of FOV-complement conditioning returning path telemetry.

    Mathematically coherent two-regime design (never mixes stochastic samples with grid points):
    1. Importance-sampling path (`total_acc >= 16`):
       Uses ONLY stochastic candidates drawn from the 3-component defensive mixture proposal
       and filtered strictly to `Support \\ V_t`, with exact proposal-corrected weights
       `w_i ∝ p(x_i) / q_mix(x_i)`.
    2. Deterministic grid-quadrature fallback (`total_acc < 16`):
       Discards ALL stochastic candidates and evaluates a deterministic uniform grid over
       `Support` (at `grid_fallback_step_m`, refining once to `0.25 m` if needed), keeping
       ONLY grid points strictly in `Support \\ V_t`. Because grid cells carry equal area,
       quadrature weights are proportional to the target Gaussian density `w_j ∝ p(x_j)`.
    3. Explicit abstention:
       If no feasible point is found at the configured sampling/grid resolution, raises
       `FeasibleRegionUnavailableError` without asserting that the mathematical complement
       is provably empty (a sub-resolution sliver could still exist).
    """
    cov_psd = _sym_psd(cov_xy, floor=1e-4)
    cov_inf = cov_psd * (proposal_inflation ** 2)
    x_min, x_max = -float(pitch_margin_m), float(pitch_length_m) + float(pitch_margin_m)
    y_min, y_max = -float(pitch_margin_m), float(pitch_width_m) + float(pitch_margin_m)
    domain_area = (x_max - x_min) * (y_max - y_min)
    log_unif_density = -math.log(max(domain_area, 1.0))

    n_draw = max(n_particles * 4, 512)
    n1 = int(n_draw * 0.50)
    n2 = int(n_draw * 0.35)
    n3 = n_draw - n1 - n2

    accepted_chunks: list[np.ndarray] = []
    total_acc = 0
    tot_n1 = tot_n2 = tot_n3 = 0

    for attempt in range(max(1, int(max_attempts))):
        cur_n3 = n3 if attempt == 0 else n3 * (2 ** attempt)
        s1 = rng.multivariate_normal(mean_xy, cov_psd, size=n1)
        s2 = rng.multivariate_normal(mean_xy, cov_inf, size=n2)
        s3 = np.column_stack(
            [rng.uniform(x_min, x_max, size=cur_n3), rng.uniform(y_min, y_max, size=cur_n3)]
        )
        cand = np.vstack([s1, s2, s3])
        tot_n1 += n1
        tot_n2 += n2
        tot_n3 += cur_n3

        in_domain = (
            (cand[:, 0] >= x_min)
            & (cand[:, 0] <= x_max)
            & (cand[:, 1] >= y_min)
            & (cand[:, 1] <= y_max)
        )
        in_fov = points_in_polygon(cand, visible_polygon)
        ok = cand[in_domain & (~in_fov)]
        if len(ok) > 0:
            accepted_chunks.append(ok)
            total_acc += len(ok)
        if total_acc >= max(32, n_particles // 2):
            break

    grid_feasible_count = 0
    grid_step_used: float | None = None

    if total_acc >= 16:
        sampling_path = "importance_sampling"
        pts_cand = np.vstack(accepted_chunks)
        tot_drawn = float(tot_n1 + tot_n2 + tot_n3)
        log_p = _log_mvnorm_pdf(pts_cand, mean_xy, cov_psd)
        log_q1 = math.log(tot_n1 / tot_drawn) + log_p
        log_q2 = math.log(tot_n2 / tot_drawn) + _log_mvnorm_pdf(pts_cand, mean_xy, cov_inf)
        log_q3 = math.log(tot_n3 / tot_drawn) + log_unif_density
        m_q = np.maximum(np.maximum(log_q1, log_q2), log_q3)
        log_q = m_q + np.log(np.exp(log_q1 - m_q) + np.exp(log_q2 - m_q) + np.exp(log_q3 - m_q))
        log_w = log_p - log_q
    else:
        # Discard stochastic candidates completely; evaluate deterministic uniform-area grid exclusively
        sampling_path = "deterministic_grid_fallback"
        step = max(float(grid_fallback_step_m), 0.25)
        grid_step_used = step
        xs = np.arange(x_min + 0.5 * step, x_max, step)
        ys = np.arange(y_min + 0.5 * step, y_max, step)
        gx, gy = np.meshgrid(xs, ys)
        grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
        grid_ok = grid_pts[~points_in_polygon(grid_pts, visible_polygon)]
        if len(grid_ok) == 0 and step > 0.25:
            # One finer deterministic probe (0.25 m) before declaring unresolved
            grid_step_used = 0.25
            xs_f = np.arange(x_min + 0.125, x_max, 0.25)
            ys_f = np.arange(y_min + 0.125, y_max, 0.25)
            gxf, gyf = np.meshgrid(xs_f, ys_f)
            grid_f = np.column_stack([gxf.ravel(), gyf.ravel()])
            grid_ok = grid_f[~points_in_polygon(grid_f, visible_polygon)]

        grid_feasible_count = len(grid_ok)
        if grid_feasible_count == 0:
            raise FeasibleRegionUnavailableError(
                f"No feasible point found in declared support [{x_min}, {x_max}] x [{y_min}, {y_max}] "
                f"outside visible polygon at configured sampling/grid resolution "
                f"(max_attempts={max_attempts}, min_grid_step_m={grid_step_used:.2f})."
            )
        pts_cand = grid_ok
        # Uniform-area quadrature points carry equal Lebesgue measure -> weight proportional to p(x)
        log_w = _log_mvnorm_pdf(pts_cand, mean_xy, cov_psd)

    log_w = log_w - float(np.max(log_w))
    w = np.exp(log_w)
    w_sum = float(np.sum(w))
    if not math.isfinite(w_sum) or w_sum <= 0.0:
        w = np.full(len(pts_cand), 1.0 / len(pts_cand), dtype=np.float64)
    else:
        w = w / w_sum

    # Systematic resampling to exactly `n_particles` equally weighted particles (preserves multimodality)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u0 = float(rng.uniform(0.0, 1.0 / n_particles))
    u_grid = u0 + np.arange(n_particles, dtype=np.float64) / n_particles
    idx = np.clip(np.searchsorted(cdf, u_grid), 0, len(pts_cand) - 1)
    pts = pts_cand[idx].copy()
    weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)

    # Hard safety invariant: NEVER return particles outside Support or inside visible_polygon
    if not np.all(np.isfinite(pts)):
        raise FeasibleRegionUnavailableError("Non-finite particles encountered after conditioning")
    if (
        np.any(pts[:, 0] < x_min - 1e-9)
        or np.any(pts[:, 0] > x_max + 1e-9)
        or np.any(pts[:, 1] < y_min - 1e-9)
        or np.any(pts[:, 1] > y_max + 1e-9)
    ):
        raise FeasibleRegionUnavailableError("Conditioned particles fell outside declared support")
    if np.any(points_in_polygon(pts, visible_polygon)):
        raise FeasibleRegionUnavailableError("Conditioned particles violated FOV complement invariant")

    summary_mean = np.sum(weights[:, None] * pts, axis=0)
    diff = pts - summary_mean[None, :]
    summary_cov = (diff.T * weights[None, :]) @ diff
    summary_cov = _sym_psd(summary_cov, floor=1e-4)
    return _ConditioningResult(
        mean_xy=summary_mean,
        cov_xy=summary_cov,
        samples_xy=pts,
        sample_weights=weights,
        sampling_path=sampling_path,
        stochastic_feasible_count=total_acc,
        grid_feasible_count=grid_feasible_count,
        grid_step_used_m=grid_step_used,
    )


def condition_gaussian_on_fov_complement(
    mean_xy: np.ndarray,
    cov_xy: np.ndarray,
    visible_polygon: np.ndarray,
    *,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    pitch_margin_m: float = 5.0,
    n_particles: int = 256,
    proposal_inflation: float = 2.5,
    max_attempts: int = 4,
    grid_fallback_step_m: float = 1.0,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Condition 2D Gaussian N(mean_xy, cov_xy) on `Support \\ visible_polygon` via safe importance sampling.

    Declared support domain:
        `Support = [-pitch_margin_m, pitch_length_m + pitch_margin_m] x [-pitch_margin_m, pitch_width_m + pitch_margin_m]`
    Forbidden region:
        `V_t = visible_polygon` (unclipped projective camera frustum).

    Sampling guarantees:
    - If adaptive defensive-mixture sampling yields `>= 16` feasible points, uses proposal-corrected
      importance weights `p(x) / q_mix(x)` on those stochastic samples exclusively.
    - If fewer than 16 feasible stochastic candidates are found, discards stochastic candidates and
      uses a deterministic uniform-area grid over `Support \\ V_t` exclusively with target density
      weights proportional to `p(x)` (never mixing stochastic and grid points).
    - If no feasible point is found at the configured sampling/grid resolution, raises
      `FeasibleRegionUnavailableError` rather than ever returning particles inside `visible_polygon`.
    """
    res = _condition_gaussian_on_fov_complement_detailed(
        mean_xy,
        cov_xy,
        visible_polygon,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
        pitch_margin_m=pitch_margin_m,
        n_particles=n_particles,
        proposal_inflation=proposal_inflation,
        max_attempts=max_attempts,
        grid_fallback_step_m=grid_fallback_step_m,
        rng=rng,
    )
    return res.mean_xy, res.cov_xy, res.samples_xy, res.sample_weights


def run_b4_ou_kalman_fov_complement(
    *,
    match_id: str,
    period: int,
    entity_id: str,
    frame_ids: np.ndarray,
    timestamps_s: np.ndarray,
    obs_xy: np.ndarray,
    visibility_categories: np.ndarray,
    camera_states: list[CameraFrameState],
    cfg: B4Config = B4Config(),
    condition_mask: np.ndarray | None = None,
    path_counts_out: dict[str, int] | None = None,
) -> list[PredictionRecord]:
    """B4 (`B4_oracle_conditioned_fov_ablation`): Oracle-conditioned FOV-complement ablation.

    IMPORTANT INTERPRETATION:
    - This method receives BOTH the exact synthetic visibility category (`camera_excluded_offscreen`
      vs. `in_fov_detector_miss`) AND the exact simulated camera frustum `V_t`.
    - It is an **oracle-conditioned geometric ablation**, NOT a deployable camera-only estimator.
    - `uses_oracle_visibility_category=True` is set on every emitted record.
    - `in_fov_detector_miss` states are NEVER forced outside `V_t` (retained as B3 Gaussian).
    - If no feasible point in `Support \\ V_t` is resolved at configured sampling/grid resolution,
      emits an explicit abstained record rather than invalid particles.
    """
    base_preds = run_b3_ou_kalman(
        match_id=match_id,
        period=period,
        entity_id=entity_id,
        frame_ids=frame_ids,
        timestamps_s=timestamps_s,
        obs_xy=obs_xy,
        visibility_categories=visibility_categories,
        cfg=cfg.b3,
    )
    # Deterministic per-entity base seed; per-step RNG keyed by (ent_seed, frame_id) is strictly causal
    ent_seed = (cfg.seed + sum((i + 1) * ord(ch) for i, ch in enumerate(entity_id)) + period * 997) % (2 ** 31 - 1)
    cfg_id = (
        f"th={cfg.b3.theta},sa={cfg.b3.sigma_a},sm={cfg.b3.sigma_meas},"
        f"M={cfg.n_particles},margin={cfg.pitch_margin_m}"
    )

    out: list[PredictionRecord] = []
    for t, rec in enumerate(base_preds):
        if rec.abstained or rec.mean_xy is None or rec.cov_xy is None:
            out.append(
                PredictionRecord(
                    **{
                        **rec.__dict__,
                        "method_id": B4_METHOD_ID,
                        "config_id": cfg_id,
                        "uses_oracle_visibility_category": True,
                        "support_margin_m": cfg.pitch_margin_m,
                    }
                )
            )
            continue

        # CRITICAL GUARD: Only apply FOV-complement conditioning when camera-excluded!
        # Never force `in_fov_detector_miss` or `visible_and_detected` outside the viewport.
        if rec.visibility_category != VIS_CAMERA_EXCLUDED or (condition_mask is not None and not bool(condition_mask[t])):
            out.append(
                PredictionRecord(
                    **{
                        **rec.__dict__,
                        "method_id": B4_METHOD_ID,
                        "config_id": cfg_id,
                        "uses_oracle_visibility_category": True,
                    }
                )
            )
            continue

        cam_state = camera_states[t]
        step_rng = np.random.default_rng((ent_seed ^ ((rec.frame_id + 1) * 2654435761)) & 0x7FFFFFFF)
        try:
            cond = _condition_gaussian_on_fov_complement_detailed(
                rec.mean_xy,
                rec.cov_xy,
                cam_state.unclipped_polygon_pitch,
                pitch_length_m=cam_state.pitch_length_m,
                pitch_width_m=cam_state.pitch_width_m,
                pitch_margin_m=cfg.pitch_margin_m,
                n_particles=cfg.n_particles,
                proposal_inflation=cfg.proposal_inflation,
                max_attempts=cfg.max_sampling_attempts,
                grid_fallback_step_m=cfg.grid_fallback_step_m,
                rng=step_rng,
            )
            if path_counts_out is not None:
                path_counts_out[cond.sampling_path] = path_counts_out.get(cond.sampling_path, 0) + 1
        except FeasibleRegionUnavailableError:
            if path_counts_out is not None:
                path_counts_out["abstained_unresolved_complement"] = (
                    path_counts_out.get("abstained_unresolved_complement", 0) + 1
                )
            out.append(
                _make_abstained(
                    match_id=rec.match_id,
                    period=rec.period,
                    frame_id=rec.frame_id,
                    timestamp_s=rec.timestamp_s,
                    entity_id=rec.entity_id,
                    horizon_s=rec.horizon_s,
                    evidence_age_s=rec.evidence_age_s,
                    visibility_category=rec.visibility_category,
                    method_id=B4_METHOD_ID,
                    config_id=cfg_id,
                    provenance=rec.provenance,
                    uses_oracle_vis=True,
                    distribution_type="abstained_infeasible_complement",
                    support_margin_m=cfg.pitch_margin_m,
                    abstention_reason="no_feasible_point_at_configured_resolution",
                )
            )
            continue

        out.append(
            PredictionRecord(
                match_id=rec.match_id,
                period=rec.period,
                frame_id=rec.frame_id,
                timestamp_s=rec.timestamp_s,
                entity_id=rec.entity_id,
                horizon_s=rec.horizon_s,
                evidence_age_s=rec.evidence_age_s,
                visibility_category=rec.visibility_category,
                method_id=B4_METHOD_ID,
                config_id=cfg_id,
                abstained=False,
                mean_xy=cond.mean_xy,
                cov_xy=cond.cov_xy,
                samples_xy=cond.samples_xy,
                sample_weights=cond.sample_weights,
                provenance=rec.provenance,
                existence_assumed=True,
                uses_oracle_visibility_category=True,
                distribution_type="weighted_particles",
                support_margin_m=cfg.pitch_margin_m,
            )
        )
    return out
