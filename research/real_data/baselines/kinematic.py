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
    pitch_margin_m: float = 2.0
    seed: int = 4242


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
        distribution_type="none",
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
    """B3: Exact Ornstein-Uhlenbeck velocity state-space Kalman filter."""
    out: list[PredictionRecord] = []
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    R = np.eye(2, dtype=np.float64) * (cfg.sigma_meas ** 2)
    I4 = np.eye(4, dtype=np.float64)

    state: np.ndarray | None = None
    cov: np.ndarray | None = None
    prev_ts: float | None = None
    first_obs_fid: int | None = None
    last_obs_fid: int | None = None
    last_obs_ts: float | None = None
    obs_count = 0
    cfg_id = f"th={cfg.theta},sa={cfg.sigma_a},sm={cfg.sigma_meas}"
    fq_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    r_var = cfg.sigma_meas ** 2

    for t in range(len(frame_ids)):
        fid = int(frame_ids[t])
        ts = float(timestamps_s[t])
        is_obs = bool(np.all(np.isfinite(obs_xy[t])))

        if state is not None and cov is not None and prev_ts is not None:
            dt = max(0.0, ts - prev_ts)
            if dt > 0.0:
                dt_key = round(dt, 6)
                fq = fq_cache.get(dt_key)
                if fq is None:
                    fq = ou_discrete_matrices(dt, cfg.theta, cfg.sigma_a)
                    fq_cache[dt_key] = fq
                F, Q = fq
                state = F @ state
                cov = F @ cov @ F.T + Q
                cov = 0.5 * (cov + cov.T)

        if is_obs:
            z = obs_xy[t].astype(np.float64)
            obs_count += 1
            if first_obs_fid is None:
                first_obs_fid = fid
            if state is None or cov is None:
                state = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
                cov = np.diag(
                    [
                        r_var,
                        r_var,
                        cfg.init_vel_std_mps ** 2,
                        cfg.init_vel_std_mps ** 2,
                    ]
                )
            else:
                # Analytical 2x2 S^{-1} + Joseph-form Kalman update for guaranteed PSD stability
                innov = z - state[:2]
                s00 = float(cov[0, 0]) + r_var
                s01 = float(cov[0, 1])
                s10 = float(cov[1, 0])
                s11 = float(cov[1, 1]) + r_var
                det_s = s00 * s11 - s01 * s10
                S_inv = np.array([[s11, -s01], [-s10, s00]], dtype=np.float64) / det_s
                K = cov[:, :2] @ S_inv
                state = state + K @ innov
                IKH = I4 - K @ H
                cov = IKH @ cov @ IKH.T + K @ R @ K.T
                cov = 0.5 * (cov + cov.T)
            last_obs_fid = fid
            last_obs_ts = ts

        prev_ts = ts
        if emit_mask is not None and not bool(emit_mask[t]):
            continue

        vis = str(visibility_categories[t])
        prov = CausalProvenance(obs_count, first_obs_fid, last_obs_fid, last_obs_ts)
        if state is None or cov is None or last_obs_ts is None:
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
                )
            )
            continue

        age = max(0.0, ts - last_obs_ts)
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
                mean_xy=state[:2].copy(),
                cov_xy=_sym_psd(cov[:2, :2]),
                samples_xy=None,
                sample_weights=None,
                provenance=prov,
                distribution_type="gaussian",
            )
        )
    return out


def condition_gaussian_on_fov_complement(
    mean_xy: np.ndarray,
    cov_xy: np.ndarray,
    visible_polygon: np.ndarray,
    *,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    pitch_margin_m: float = 2.0,
    n_particles: int = 256,
    proposal_inflation: float = 2.5,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Condition 2D Gaussian N(mean_xy, cov_xy) on `PitchApron \\ visible_polygon` via importance sampling.

    Uses a 3-component defensive mixture proposal over `[-m, L+m] x [-m, W+m]` (where `m = pitch_margin_m`
    accommodates legitimate goal-mouth and touchline run-off positions):
      - 50% from the target Gaussian N(mu, Sigma)
      - 35% from an inflated Gaussian N(mu, inflation^2 * Sigma) to handle cases where mu lies inside V_t
      - 15% uniform over the extended pitch domain so feasible off-screen modes are never missed

    Accepted particles strictly satisfy `in_pitch_apron` AND `~in_visible_polygon`, preserving
    multimodality (e.g., split left/right off-screen regions) without collapsing to a single Gaussian.
    Returns `(summary_mean, summary_cov, accepted_samples, normalized_weights)`.
    """
    cov_psd = _sym_psd(cov_xy, floor=1e-4)
    cov_inf = cov_psd * (proposal_inflation ** 2)
    x_min, x_max = -pitch_margin_m, pitch_length_m + pitch_margin_m
    y_min, y_max = -pitch_margin_m, pitch_width_m + pitch_margin_m
    domain_area = (x_max - x_min) * (y_max - y_min)
    log_unif_density = -math.log(max(domain_area, 1.0))

    n_draw = max(n_particles * 4, 512)
    n1 = int(n_draw * 0.50)
    n2 = int(n_draw * 0.35)
    n3 = n_draw - n1 - n2

    s1 = rng.multivariate_normal(mean_xy, cov_psd, size=n1)
    s2 = rng.multivariate_normal(mean_xy, cov_inf, size=n2)
    s3 = np.column_stack(
        [
            rng.uniform(x_min, x_max, size=n3),
            rng.uniform(y_min, y_max, size=n3),
        ]
    )
    cand = np.vstack([s1, s2, s3])

    in_domain = (
        (cand[:, 0] >= x_min)
        & (cand[:, 0] <= x_max)
        & (cand[:, 1] >= y_min)
        & (cand[:, 1] <= y_max)
    )
    in_fov = points_in_polygon(cand, visible_polygon)
    feasible = in_domain & (~in_fov)
    pts = cand[feasible]

    # Fallback if the visible polygon covers nearly the entire pitch
    if len(pts) < 16:
        extra = np.column_stack(
            [
                rng.uniform(x_min, x_max, size=2048),
                rng.uniform(y_min, y_max, size=2048),
            ]
        )
        extra_ok = extra[~points_in_polygon(extra, visible_polygon)]
        if len(extra_ok) > 0:
            pts = np.vstack([pts, extra_ok]) if len(pts) > 0 else extra_ok

    if len(pts) == 0:
        # Extreme degenerate case: polygon covers 100% of pitch apron -> fall back cleanly to clipped Gaussian samples
        pts = np.clip(s1[:n_particles], [x_min, y_min], [x_max, y_max])
        weights = np.full(len(pts), 1.0 / len(pts), dtype=np.float64)
    else:
        # Exact log importance weights: log p_target(x) - log q_mix(x)
        log_p = _log_mvnorm_pdf(pts, mean_xy, cov_psd)
        log_q1 = math.log(0.50) + log_p
        log_q2 = math.log(0.35) + _log_mvnorm_pdf(pts, mean_xy, cov_inf)
        log_q3 = math.log(0.15) + log_unif_density
        m_q = np.maximum(np.maximum(log_q1, log_q2), log_q3)
        log_q = m_q + np.log(np.exp(log_q1 - m_q) + np.exp(log_q2 - m_q) + np.exp(log_q3 - m_q))
        log_w = log_p - log_q
        log_w -= float(np.max(log_w))
        w = np.exp(log_w)
        w_sum = float(np.sum(w))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            w = np.full(len(pts), 1.0 / len(pts), dtype=np.float64)
        else:
            w = w / w_sum

        # Systematic resampling to exactly `n_particles` equally weighted particles (preserves multimodality cleanly)
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        u0 = float(rng.uniform(0.0, 1.0 / n_particles))
        u_grid = u0 + np.arange(n_particles, dtype=np.float64) / n_particles
        idx = np.searchsorted(cdf, u_grid)
        idx = np.clip(idx, 0, len(pts) - 1)
        pts = pts[idx]
        weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)

    summary_mean = np.sum(weights[:, None] * pts, axis=0)
    diff = pts - summary_mean[None, :]
    summary_cov = (diff.T * weights[None, :]) @ diff
    summary_cov = _sym_psd(summary_cov, floor=1e-4)
    return summary_mean, summary_cov, pts, weights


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
) -> list[PredictionRecord]:
    """B4: OU-Kalman conditioned on FOV complement ONLY for `camera_excluded_offscreen` states.

    Explicitly marks `uses_oracle_visibility_category=True` because deciding whether a missing
    detection is camera-excluded vs. an in-FOV detector miss uses the experiment's synthetic
    visibility label (not inferred from image detections).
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
    cfg_id = f"th={cfg.b3.theta},sa={cfg.b3.sigma_a},sm={cfg.b3.sigma_meas},M={cfg.n_particles}"

    out: list[PredictionRecord] = []
    for t, rec in enumerate(base_preds):
        if rec.abstained or rec.mean_xy is None or rec.cov_xy is None:
            out.append(
                PredictionRecord(
                    **{
                        **rec.__dict__,
                        "method_id": "B4_ou_kalman_fov_complement",
                        "config_id": cfg_id,
                        "uses_oracle_visibility_category": True,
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
                        "method_id": "B4_ou_kalman_fov_complement",
                        "config_id": cfg_id,
                        "uses_oracle_visibility_category": True,
                    }
                )
            )
            continue

        cam_state = camera_states[t]
        step_rng = np.random.default_rng((ent_seed ^ ((rec.frame_id + 1) * 2654435761)) & 0x7FFFFFFF)
        mean_c, cov_c, pts, weights = condition_gaussian_on_fov_complement(
            rec.mean_xy,
            rec.cov_xy,
            cam_state.unclipped_polygon_pitch,
            pitch_length_m=cam_state.pitch_length_m,
            pitch_width_m=cam_state.pitch_width_m,
            pitch_margin_m=cfg.pitch_margin_m,
            n_particles=cfg.n_particles,
            proposal_inflation=cfg.proposal_inflation,
            rng=step_rng,
        )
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
                method_id="B4_ou_kalman_fov_complement",
                config_id=cfg_id,
                abstained=False,
                mean_xy=mean_c,
                cov_xy=cov_c,
                samples_xy=pts,
                sample_weights=weights,
                provenance=rec.provenance,
                existence_assumed=True,
                uses_oracle_visibility_category=True,
                distribution_type="weighted_particles",
            )
        )
    return out
