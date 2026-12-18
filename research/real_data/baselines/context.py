"""Week 4 causal context-aware off-screen state estimators (B5 family).

Key design principles:
1. STRICT CAUSALITY & ZERO LEAKAGE:
   - Consumes ONLY camera-masked player detections `obs_xy[t]` (`NaN` whenever unobserved) and
     camera-masked ball detections `ball_obs_xy[t]` (`NaN` whenever outside FOV, missing, or dropped).
   - Never reads hidden off-screen ground truth, future frames, provider events, or static provider roles.
   - Never reads `visibility_categories` during inference (100% non-oracle; `uses_oracle_visibility_category=False`).
   - All online state lives inside a single period call so halves never mix histories.
2. PROVIDER-ROLE-FREE DYNAMIC TEAM STRUCTURE:
   - Adapts role-anchored team-centroid voting (Choi et al. 2026) to require ZERO static role strings
     or goalkeeper labels (which are absent in Metrica Sample_Game_1/2 and incompatible across providers).
   - Learns causal online Welford statistics of pairwise relative offsets `p_i(t') - p_j(t')` over
     past co-observed frames (`t' <= t`) within the same period for every same-team pair `(i, j)`.
   - Combines inverse-variance-weighted teammate votes with B2 via generalized / tempered
     product-of-Gaussians fusion (default `fusion_mode="tempered_pog"`), Fast Covariance Intersection
     (`fusion_mode="fast_ci"`, Niehsen 2002, requiring no independence assumption), or empirically
     correlation-inflated fusion (`fusion_mode="corr_inflated"`). Explicitly preserves irreducible
     relative pair variance + inter-teammate vote spread + small-team uncertainty penalty.
     NOTE: B2 and team-context residuals are NOT conditionally independent (they share target
     history and common-mode solo deviations); `tempered_pog` is an approximate fusion rule, not an
     exact Bayesian posterior.
3. GRACEFUL FALLBACK TO B2:
   - Whenever contextual evidence is unavailable, stale, or below minimum teammate count, contextual
     precision is identically zero and B5 reduces bit-for-bit to `B2_windowed_damped_cv`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from .contract import CausalProvenance, PredictionRecord
from .kinematic import B2Config, _estimate_windowed_velocity, _make_abstained, _sym_psd

B5_TEAM_METHOD_ID = "B5_team_shape_context"
B5_BALL_METHOD_ID = "B5_ball_delta_ablation"
B5_COMBINED_METHOD_ID = "B5_team_ball_combined"


@dataclass(frozen=True)
class B5Config:
    """Configuration for causal context-aware Gaussian fusion over B2."""

    b2: B2Config = B2Config(window_s=0.6, damping_gamma=0.35, q_pos_m2ps2=0.6)
    # Team-shape co-observed relative-offset voting
    use_team_context: bool = True
    lambda_team: float = 1.0
    min_pair_obs: int = 5
    min_teammates: int = 2
    pair_var_floor_m2: float = 25.0
    few_teammates_var_m2: float = 40.0
    # Pair-offset temporal memory: "all_history" (Welford), "ema", or "rolling_window"
    pair_memory_mode: str = "all_history"
    pair_ema_halflife_s: float = 180.0
    pair_window_s: float = 300.0
    # Fusion rule: "tempered_pog" (Week 4 ref), "fast_ci" (Niehsen 2002 CI), or "corr_inflated"
    fusion_mode: str = "tempered_pog"
    residual_corr_x: float = 0.0
    residual_corr_y: float = 0.0
    # Causal bounded ball-displacement cue (strictly camera-masked ball only)
    use_ball_context: bool = False
    lambda_ball: float = 0.5
    ball_gain_x: float = 0.25
    ball_gain_y: float = 0.12
    ball_delta_clip_m: float = 35.0
    max_ball_age_s: float = 1.0
    ball_base_var_m2: float = 100.0
    ball_age_var_m2ps: float = 12.0
    ball_staleness_var_m2ps: float = 60.0
    method_id: str = B5_TEAM_METHOD_ID


def run_b5_context_aware(
    *,
    match_id: str,
    period: int,
    frame_ids: np.ndarray,
    timestamps_s: np.ndarray,
    entity_ids: list[str],
    team_ids: list[str],
    obs_xy: np.ndarray,
    visibility_categories: np.ndarray,
    ball_obs_xy: np.ndarray | None = None,
    cfg: B5Config = B5Config(),
    emit_mask: np.ndarray | None = None,
    context_meta_out: dict[tuple[int, int, str], dict[str, object]] | None = None,
    in_frame_teammate_perm_seed: int | None = None,
) -> list[PredictionRecord]:
    """Run causal multi-entity B5 context-aware estimator across one complete period.

    Args:
        frame_ids: (T,) int frame IDs for this period.
        timestamps_s: (T,) float monotonic period-relative timestamps in seconds.
        entity_ids: length-N entity IDs active in this period.
        team_ids: length-N observable team affiliations.
        obs_xy: (T, N, 2) strictly masked player observations (`np.nan` whenever unobserved).
        visibility_categories: (T, N) category labels used ONLY to annotate output records
            (never read inside inference logic; B5 is strictly non-oracle).
        ball_obs_xy: optional (T, 2) strictly camera-masked ball observations (`np.nan` when invisible/dropped).
        cfg: `B5Config` controlling team and/or ball context fusion.
        emit_mask: optional (T, N) boolean mask specifying which `(t, i)` predictions to emit.
        context_meta_out: optional dict populated with `(period, frame_id, entity_id) -> context diagnostics`
            for post-hoc stratified evaluation (never fed back into inference).
    """
    t_len, n_ent, dims = obs_xy.shape
    if dims != 2 or len(frame_ids) != t_len or len(timestamps_s) != t_len:
        raise ValueError("Shape mismatch in run_b5_context_aware time/obs inputs")
    if len(entity_ids) != n_ent or len(team_ids) != n_ent or visibility_categories.shape != (t_len, n_ent):
        raise ValueError("Shape mismatch in run_b5_context_aware entity/category inputs")
    if ball_obs_xy is not None and ball_obs_xy.shape != (t_len, 2):
        raise ValueError("ball_obs_xy must have shape (T, 2)")

    b2_cfg = cfg.b2
    cfg_id = (
        f"team={int(cfg.use_team_context)}(l={cfg.lambda_team},pf={cfg.pair_var_floor_m2},"
        f"mt={cfg.min_teammates}),ball={int(cfg.use_ball_context)}(l={cfg.lambda_ball},"
        f"gx={cfg.ball_gain_x},gy={cfg.ball_gain_y})"
    )

    # Observable same-team adjacency (excluding self; ignoring empty/unknown team IDs)
    same_team = np.zeros((n_ent, n_ent), dtype=bool)
    for i in range(n_ent):
        ti = str(team_ids[i]).strip()
        if not ti:
            continue
        for j in range(n_ent):
            if i != j and str(team_ids[j]).strip() == ti:
                same_team[i, j] = True

    # Per-entity causal B2 kinematic state (strictly identical to run_b2_windowed_damped_cv!)
    hist_t: list[list[float]] = [[] for _ in range(n_ent)]
    hist_xy: list[list[np.ndarray]] = [[] for _ in range(n_ent)]
    first_obs_fid: list[int | None] = [None] * n_ent
    last_obs_fid: list[int | None] = [None] * n_ent
    last_obs_ts: list[float | None] = [None] * n_ent
    last_vel: list[np.ndarray] = [np.zeros(2, dtype=np.float64) for _ in range(n_ent)]
    last_vel_ts: list[float | None] = [None] * n_ent

    # Causal online statistics for co-observed same-team pairwise relative offsets p_i - p_j
    pair_n = np.zeros((n_ent, n_ent), dtype=np.float64)
    pair_mean = np.zeros((n_ent, n_ent, 2), dtype=np.float64)
    pair_m2 = np.zeros((n_ent, n_ent, 2), dtype=np.float64)
    # Additional state for EMA or rolling-window pair memory modes
    pair_ema_var = np.zeros((n_ent, n_ent, 2), dtype=np.float64)
    pair_last_ts = np.full((n_ent, n_ent), -1e9, dtype=np.float64)
    pair_win_frames: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque()
    pair_win_sum = np.zeros((n_ent, n_ent, 2), dtype=np.float64)
    pair_win_sumsq = np.zeros((n_ent, n_ent, 2), dtype=np.float64)
    perm_rng = np.random.default_rng(in_frame_teammate_perm_seed) if in_frame_teammate_perm_seed is not None else None

    # Causal camera-masked ball state
    last_ball_xy: np.ndarray | None = None
    last_ball_ts: float | None = None
    exit_ball_xy: list[np.ndarray | None] = [None] * n_ent
    exit_ball_ts: list[float | None] = [None] * n_ent

    out: list[PredictionRecord] = []

    for t in range(t_len):
        fid = int(frame_ids[t])
        ts = float(timestamps_s[t])

        # 1. Update causal ball state strictly from camera-masked ball observation at <= t
        ball_obs_now = False
        if ball_obs_xy is not None and bool(np.all(np.isfinite(ball_obs_xy[t]))):
            last_ball_xy = ball_obs_xy[t].astype(np.float64).copy()
            last_ball_ts = ts
            ball_obs_now = True

        # 2. Identify currently observable players purely from finite `obs_xy[t]` (NEVER from GT or category labels!)
        vis_mask = np.all(np.isfinite(obs_xy[t]), axis=1)
        v_idx = np.flatnonzero(vis_mask)

        # Update causal B2 history for every currently observed player
        for i in v_idx:
            pt = obs_xy[t, i].astype(np.float64).copy()
            hist_t[i].append(ts)
            hist_xy[i].append(pt)
            while len(hist_t[i]) > 2 and (ts - hist_t[i][0]) > max(b2_cfg.window_s * 3.0, 2.0):
                hist_t[i].pop(0)
                hist_xy[i].pop(0)
            if first_obs_fid[i] is None:
                first_obs_fid[i] = fid
            dt_v = (ts - last_vel_ts[i]) if last_vel_ts[i] is not None else None
            last_vel[i] = _estimate_windowed_velocity(
                hist_t[i],
                hist_xy[i],
                b2_cfg.window_s,
                b2_cfg.max_speed_mps,
                b2_cfg.max_accel_mps2,
                last_vel[i] if last_vel_ts[i] is not None else None,
                dt_v,
            )
            last_vel_ts[i] = ts
            last_obs_fid[i] = fid
            last_obs_ts[i] = ts
            if last_ball_xy is not None and last_ball_ts is not None:
                exit_ball_xy[i] = last_ball_xy.copy()
                exit_ball_ts[i] = last_ball_ts

        # Expire out-of-window frames first when in rolling_window mode (strictly [ts - pair_window_s, ts])
        if cfg.use_team_context and cfg.pair_memory_mode == "rolling_window":
            win_s = max(float(cfg.pair_window_s), 1.0)
            while pair_win_frames and (ts - pair_win_frames[0][0]) > win_s:
                _, o_ii, o_jj, o_d = pair_win_frames.popleft()
                pair_n[o_ii, o_jj] = np.maximum(pair_n[o_ii, o_jj] - 1.0, 0.0)
                pair_win_sum[o_ii, o_jj] -= o_d
                pair_win_sumsq[o_ii, o_jj] -= o_d * o_d

        # Update causal co-observed same-team pairwise offsets (strictly <= t, visible pairs only)
        if cfg.use_team_context and len(v_idx) >= 2:
            pts_v = obs_xy[t, v_idx].astype(np.float64)
            # Vectorized pairwise update over currently visible players (N_vis <= 22)
            diff_mat = pts_v[:, None, :] - pts_v[None, :, :]  # (Nv, Nv, 2)
            st_sub = same_team[np.ix_(v_idx, v_idx)]
            ii_loc, jj_loc = np.nonzero(st_sub)
            if len(ii_loc) > 0:
                ii_g = v_idx[ii_loc]
                jj_g = v_idx[jj_loc]
                d_vals = diff_mat[ii_loc, jj_loc]
                if cfg.pair_memory_mode == "all_history":
                    pair_n[ii_g, jj_g] += 1.0
                    n_cur = pair_n[ii_g, jj_g][:, None]
                    old_mean = pair_mean[ii_g, jj_g]
                    delta = d_vals - old_mean
                    new_mean = old_mean + delta / n_cur
                    pair_mean[ii_g, jj_g] = new_mean
                    pair_m2[ii_g, jj_g] += delta * (d_vals - new_mean)
                elif cfg.pair_memory_mode == "ema":
                    ln2_inv_hl = math.log(2.0) / max(float(cfg.pair_ema_halflife_s), 1.0)
                    pair_n[ii_g, jj_g] += 1.0
                    n_cur = pair_n[ii_g, jj_g]
                    is_first = n_cur == 1.0
                    dt_p = np.maximum(0.0, ts - pair_last_ts[ii_g, jj_g])
                    decay = np.exp(-ln2_inv_hl * dt_p)
                    alpha = np.minimum(np.maximum(1.0 - decay, 1.0 / np.minimum(n_cur, 50.0)), 0.5)
                    alpha_2 = np.where(is_first, 1.0, alpha)[:, None]
                    old_mean = pair_mean[ii_g, jj_g]
                    diff_e = d_vals - old_mean
                    pair_mean[ii_g, jj_g] = np.where(is_first[:, None], d_vals, old_mean + alpha_2 * diff_e)
                    old_var = pair_ema_var[ii_g, jj_g]
                    pair_ema_var[ii_g, jj_g] = np.where(
                        is_first[:, None], 0.0, (1.0 - alpha_2) * (old_var + alpha_2 * diff_e * diff_e)
                    )
                    pair_last_ts[ii_g, jj_g] = ts
                elif cfg.pair_memory_mode == "rolling_window":
                    pair_win_frames.append((ts, ii_g, jj_g, d_vals))
                    pair_n[ii_g, jj_g] += 1.0
                    pair_win_sum[ii_g, jj_g] += d_vals
                    pair_win_sumsq[ii_g, jj_g] += d_vals * d_vals
                else:
                    raise ValueError(f"Unknown pair_memory_mode: {cfg.pair_memory_mode}")

        # 3. Emit predictions for requested `(t, i)` entries
        if emit_mask is not None:
            emit_indices = np.flatnonzero(emit_mask[t])
        else:
            emit_indices = np.arange(n_ent)

        for i in emit_indices:
            eid = entity_ids[i]
            vis_cat = str(visibility_categories[t, i])
            prov = CausalProvenance(len(hist_t[i]), first_obs_fid[i], last_obs_fid[i], last_obs_ts[i])

            if last_obs_ts[i] is None or not hist_xy[i]:
                out.append(
                    _make_abstained(
                        match_id=match_id,
                        period=period,
                        frame_id=fid,
                        timestamp_s=ts,
                        entity_id=eid,
                        horizon_s=0.0,
                        evidence_age_s=None,
                        visibility_category=vis_cat,
                        method_id=cfg.method_id,
                        config_id=cfg_id,
                        provenance=prov,
                    )
                )
                continue

            age = max(0.0, ts - last_obs_ts[i])
            if b2_cfg.damping_gamma > 1e-6:
                psi = (1.0 - math.exp(-b2_cfg.damping_gamma * age)) / b2_cfg.damping_gamma
            else:
                psi = age

            # Exact B2 kinematic predictive Gaussian N(mu_b2, var_b2 * I)
            mu_b2 = hist_xy[i][-1] + last_vel[i] * psi
            var_b2 = (
                (b2_cfg.obs_sigma_m ** 2)
                + ((b2_cfg.vel_sigma_mps * psi) ** 2)
                + b2_cfg.q_pos_m2ps2 * (age ** 2)
            )
            prec_b2 = np.array([1.0 / var_b2, 1.0 / var_b2], dtype=np.float64)

            prec_total = prec_b2.copy()
            weighted_num = prec_b2 * mu_b2

            # Count visible & co-observed same-team teammates (used for inference AND diagnostics)
            vis_tm_all = [int(j) for j in v_idx if same_team[i, j]]
            coobs_tm = [j for j in vis_tm_all if pair_n[i, j] >= cfg.min_pair_obs]
            n_coobs_tm = len(coobs_tm)
            team_used = False
            mu_tm: np.ndarray | None = None
            var_tm: np.ndarray | None = None

            # Only apply contextual fusion when target is currently unobserved (age > 0);
            # when target itself is observed at t (age == 0), kinematic anchor is exact.
            if age > 0.0 and cfg.use_team_context and cfg.lambda_team > 0.0 and n_coobs_tm >= cfg.min_teammates:
                j_arr = np.asarray(coobs_tm, dtype=np.int64)
                # Optional valid negative control: permute teammate IDs within the exact currently visible
                # same-team detection set (preserving availability, K(t), camera-consistency, and team centroid!)
                if perm_rng is not None and len(j_arr) >= 2:
                    pos_j = obs_xy[t, perm_rng.permutation(j_arr)].astype(np.float64)
                else:
                    pos_j = obs_xy[t, j_arr].astype(np.float64)
                if cfg.pair_memory_mode == "rolling_window":
                    nc_j = np.maximum(pair_n[i, j_arr], 1.0)[:, None]
                    p_mean_j = pair_win_sum[i, j_arr] / nc_j
                    p_var_j = np.maximum(pair_win_sumsq[i, j_arr] / nc_j - p_mean_j * p_mean_j, 0.0)
                    votes = pos_j + p_mean_j
                    pvars = p_var_j + float(cfg.pair_var_floor_m2)
                elif cfg.pair_memory_mode == "ema":
                    votes = pos_j + pair_mean[i, j_arr]  # (K, 2)
                    pvars = pair_ema_var[i, j_arr] + float(cfg.pair_var_floor_m2)
                else:
                    votes = pos_j + pair_mean[i, j_arr]  # (K, 2)
                    pvars = (
                        pair_m2[i, j_arr] / np.maximum(pair_n[i, j_arr] - 1.0, 1.0)[:, None]
                    ) + float(cfg.pair_var_floor_m2)  # (K, 2)
                w_inv = 1.0 / pvars
                w_sum = np.sum(w_inv, axis=0)
                mu_tm = np.sum(w_inv * votes, axis=0) / w_sum
                mean_pvar = np.sum(w_inv * pvars, axis=0) / w_sum
                spread_var = np.sum(w_inv * ((votes - mu_tm[None, :]) ** 2), axis=0) / w_sum
                var_tm = mean_pvar + spread_var + (float(cfg.few_teammates_var_m2) / float(n_coobs_tm))
                prec_tm = float(cfg.lambda_team) / np.maximum(var_tm, 1e-6)
                prec_total += prec_tm
                weighted_num += prec_tm * mu_tm
                team_used = True

            # Causal camera-masked ball-displacement branch
            ball_age_s = (ts - last_ball_ts) if last_ball_ts is not None else None
            ball_used = False
            if (
                age > 0.0
                and cfg.use_ball_context
                and cfg.lambda_ball > 0.0
                and last_ball_xy is not None
                and ball_age_s is not None
                and ball_age_s <= cfg.max_ball_age_s + 1e-9
                and exit_ball_xy[i] is not None
                and exit_ball_ts[i] is not None
                and (last_obs_ts[i] - exit_ball_ts[i]) <= cfg.max_ball_age_s + 1e-9
            ):
                db = np.clip(
                    last_ball_xy - exit_ball_xy[i],
                    -float(cfg.ball_delta_clip_m),
                    float(cfg.ball_delta_clip_m),
                )
                mu_ball = hist_xy[i][-1] + np.array([cfg.ball_gain_x, cfg.ball_gain_y], dtype=np.float64) * db
                v_ball = (
                    float(cfg.ball_base_var_m2)
                    + float(cfg.ball_age_var_m2ps) * age
                    + float(cfg.ball_staleness_var_m2ps) * max(0.0, ball_age_s)
                )
                prec_ball = np.array([cfg.lambda_ball / v_ball, cfg.lambda_ball / v_ball], dtype=np.float64)
                prec_total += prec_ball
                weighted_num += prec_ball * mu_ball
                ball_used = True

            if not team_used and not ball_used:
                # Exact bit-for-bit fallback to B2_windowed_damped_cv
                mean_xy = mu_b2.copy()
                cov_xy = np.eye(2, dtype=np.float64) * var_b2
            elif team_used and (not ball_used) and cfg.fusion_mode == "fast_ci":
                # Fast Covariance Intersection (Niehsen 2002): provably conservative for ANY unknown
                # cross-correlation rho in [-1, 1] between B2 and TeamOnly!
                assert mu_tm is not None and var_tm is not None
                v1 = np.array([var_b2, var_b2], dtype=np.float64)
                v2 = np.maximum(var_tm, 1e-6) / max(float(cfg.lambda_team), 1e-6)
                omega = v2 / (v1 + v2)  # smooth convex weight in (0, 1)
                p_ci = omega / v1 + (1.0 - omega) / v2
                v_ci = 1.0 / p_ci
                mean_xy = v_ci * ((omega / v1) * mu_b2 + ((1.0 - omega) / v2) * mu_tm)
                cov_xy = _sym_psd(np.diag(v_ci), floor=1e-6)
            elif team_used and (not ball_used) and cfg.fusion_mode == "corr_inflated":
                # Exact analytical MSE variance of the PoG mean under empirically estimated residual
                # correlation rho = (residual_corr_x, residual_corr_y) between e_B2 and e_team.
                assert mu_tm is not None and var_tm is not None
                v1 = np.array([var_b2, var_b2], dtype=np.float64)
                v2 = np.maximum(var_tm, 1e-6)
                p1 = 1.0 / v1
                p2 = float(cfg.lambda_team) / v2
                alpha = p1 / (p1 + p2)
                mean_xy = alpha * mu_b2 + (1.0 - alpha) * mu_tm
                rho = np.clip(np.array([cfg.residual_corr_x, cfg.residual_corr_y], dtype=np.float64), -0.95, 0.95)
                v_corr = (
                    (alpha ** 2) * v1
                    + ((1.0 - alpha) ** 2) * v2
                    + 2.0 * rho * alpha * (1.0 - alpha) * np.sqrt(v1 * v2)
                )
                cov_xy = _sym_psd(np.diag(v_corr), floor=1e-6)
            else:
                var_fused = 1.0 / prec_total
                mean_xy = weighted_num * var_fused
                cov_xy = _sym_psd(np.diag(var_fused), floor=1e-6)

            if context_meta_out is not None:
                context_meta_out[(period, fid, eid)] = {
                    "n_visible_teammates": len(vis_tm_all),
                    "n_coobs_teammates": n_coobs_tm,
                    "team_context_used": team_used,
                    "ball_obs_now": ball_obs_now,
                    "ball_age_s": round(float(ball_age_s), 3) if ball_age_s is not None else None,
                    "ball_context_used": ball_used,
                    "mu_b2": mu_b2.tolist(),
                    "var_b2": float(var_b2),
                    "mu_team": mu_tm.tolist() if mu_tm is not None else None,
                    "var_team": var_tm.tolist() if var_tm is not None else None,
                }

            out.append(
                PredictionRecord(
                    match_id=match_id,
                    period=period,
                    frame_id=fid,
                    timestamp_s=ts,
                    entity_id=eid,
                    horizon_s=age,
                    evidence_age_s=age,
                    visibility_category=vis_cat,
                    method_id=cfg.method_id,
                    config_id=cfg_id,
                    abstained=False,
                    mean_xy=mean_xy,
                    cov_xy=cov_xy,
                    samples_xy=None,
                    sample_weights=None,
                    provenance=prov,
                    uses_oracle_visibility_category=False,
                    distribution_type="gaussian",
                )
            )
    return out
