"""Small, deterministic position prediction baselines in metres."""

from __future__ import annotations

import math
import numpy as np


def _observations(track):
    return sorted(track, key=lambda r: int(r["frame_id"]))


def last_observed(track, target_frame, fps):
    obs = [r for r in _observations(track) if int(r["frame_id"]) < target_frame]
    if not obs:
        return None
    r = obs[-1]
    return float(r["pitch_x_m"]), float(r["pitch_y_m"])


def constant_velocity(track, target_frame, fps, max_speed_mps=12.0):
    obs = [r for r in _observations(track) if int(r["frame_id"]) < target_frame]
    if not obs:
        return None
    a = obs[-1]
    if len(obs) < 2:
        return float(a["pitch_x_m"]), float(a["pitch_y_m"])
    b = obs[-2]
    dt = (int(a["frame_id"]) - int(b["frame_id"])) / fps
    if dt <= 0:
        return float(a["pitch_x_m"]), float(a["pitch_y_m"])
    vx = (float(a["pitch_x_m"]) - float(b["pitch_x_m"])) / dt
    vy = (float(a["pitch_y_m"]) - float(b["pitch_y_m"])) / dt
    speed = math.hypot(vx, vy)
    if speed > max_speed_mps:
        vx, vy = vx * max_speed_mps / speed, vy * max_speed_mps / speed
    horizon = (target_frame - int(a["frame_id"])) / fps
    return float(a["pitch_x_m"]) + vx * horizon, float(a["pitch_y_m"]) + vy * horizon


def kalman_constant_velocity(track, target_frame, fps, process_noise=1.0, measurement_noise=0.25):
    """Independent x/y constant-velocity Kalman filter; inputs are observations only."""
    obs = _observations([r for r in track if int(r["frame_id"]) < target_frame])
    if not obs:
        return None
    state = None
    cov = None
    prev = None
    H = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    R = np.eye(2) * measurement_noise
    for row in obs:
        frame = int(row["frame_id"])
        z = np.array([float(row["pitch_x_m"]), float(row["pitch_y_m"])])
        if state is None:
            state = np.array([z[0], z[1], 0., 0.])
            cov = np.diag([measurement_noise, measurement_noise, 25., 25.])
        else:
            dt = max((frame - prev) / fps, 1 / fps)
            F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1.]], float)
            q = process_noise
            Q = q * np.array([[dt**4/4, 0, dt**3/2, 0], [0, dt**4/4, 0, dt**3/2], [dt**3/2, 0, dt**2, 0], [0, dt**3/2, 0, dt**2]])
            state, cov = F @ state, F @ cov @ F.T + Q
            innovation = z - H @ state
            S = H @ cov @ H.T + R
            K = cov @ H.T @ np.linalg.inv(S)
            state, cov = state + K @ innovation, (np.eye(4) - K @ H) @ cov
        prev = frame
    dt = (target_frame - prev) / fps
    return float(state[0] + state[2] * dt), float(state[1] + state[3] * dt)


def role_prior(track, target_frame, fps, population):
    """Role-conditioned moving prior: shrink extrapolation toward role/phase mean."""
    pred = constant_velocity(track, target_frame, fps)
    if pred is None:
        return None
    last = _observations(track)[-1]
    role = last.get("role")
    target_id = str(last.get("player_id")) if last.get("player_id") is not None else None
    # Same-frame peer labels are allowed observations; exclude the hidden target.
    # Future rows are always rejected, even if a caller passes the full dataset.
    cohort = [r for r in population if r.get("role") == role and int(r["frame_id"]) <= target_frame
              and not (int(r["frame_id"]) == target_frame and target_id is not None
                       and str(r.get("player_id")) == target_id)]
    if not cohort:
        return pred
    # Prefer current visible peers, otherwise use only the latest past sample.
    latest = target_frame if any(int(r["frame_id"]) == target_frame for r in cohort) else max(int(r["frame_id"]) for r in cohort)
    peers = [r for r in cohort if int(r["frame_id"]) == latest]
    if not peers:
        peers = cohort
    px = float(np.median([r["pitch_x_m"] for r in peers]))
    py = float(np.median([r["pitch_y_m"] for r in peers]))
    alpha = min(0.2, max(0.0, (target_frame - int(last["frame_id"])) / fps * 0.04))
    return ((1-alpha)*pred[0]+alpha*px, (1-alpha)*pred[1]+alpha*py)


def ghost_tracks_baseline(track, target_frame, fps, *, pitch_w=105., pitch_h=68., formation_pull=.05):
    """Match goalX ghost_tracks.py in metre units, avoiding pixel-scale mismatch."""
    obs = _observations([r for r in track if int(r["frame_id"]) < target_frame])
    if not obs:
        return None
    visible = obs[-5:]
    vx = vy = 0.0
    if len(visible) >= 2:
        dt = (int(visible[-1]["frame_id"]) - int(visible[0]["frame_id"])) / fps
        if dt > 0:
            vx = (visible[-1]["pitch_x_m"] - visible[0]["pitch_x_m"]) / dt
            vy = (visible[-1]["pitch_y_m"] - visible[0]["pitch_y_m"]) / dt
    speed = math.hypot(vx, vy)
    if speed > 12:
        vx, vy = vx*12/speed, vy*12/speed
    a = obs[-1]
    steps = target_frame - int(a["frame_id"])
    horizon = steps / fps
    medx = float(np.median([r["pitch_x_m"] for r in obs]))
    medy = float(np.median([r["pitch_y_m"] for r in obs]))
    pull = min(formation_pull * steps, .5)
    return (float(np.clip((a["pitch_x_m"]+vx*horizon)*(1-pull)+medx*pull, 0, pitch_w)),
            float(np.clip((a["pitch_y_m"]+vy*horizon)*(1-pull)+medy*pull, 0, pitch_h)))


BASELINES = {
    "last_observed": last_observed,
    "constant_velocity": constant_velocity,
    "kalman_constant_velocity": kalman_constant_velocity,
    "role_conditioned_prior": role_prior,
    "goalx_ghost_tracks": ghost_tracks_baseline,
}
