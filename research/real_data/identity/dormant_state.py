"""Week 6 online full-pitch dormant-identity & spatial state manager (zero persistent IDs).

Maintains active and dormant player identity hypotheses using ONLY anonymous local tracklets
from `FragmentedPeriodStream`. For each dormant hypothesis, propagates:
- B2 causal windowed damped constant velocity (`B2Config` locked from Week 2).
- B5 online co-observed teammate relative-offset fusion (`B5Config` locked from Week 4),
  strictly learned over online identity hypotheses (never provider entity IDs).
- Week 5 current-frame non-recursive negative-evidence filtering (`NegativeEvidenceConfig`
  locked at `p_det=0.92`) using sanitized `EstimatedCameraObservation` only.

Crucial invariants:
- Uncertainty grows monotonically with evidence age (`t - last_obs_ts`); dormant identities
  never become artificially certain.
- Non-recursive temporal boundary: negative evidence is applied independently to the causal
  prior and NEVER compounded recursively across consecutive unobserved frames.
- Strictly zero access to `FragmentationGroundTruth`, persistent `entity_ids`, or future frames.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import numpy as np

from baselines.context import B5Config
from baselines.kinematic import B2Config, _estimate_windowed_velocity, _sym_psd
from baselines.negative_evidence import (
    NegativeEvidenceConfig,
    update_batch_gaussians_with_negative_evidence,
)
from visibility.camera_uncertainty import EstimatedCameraObservation


@dataclass
class IdentityHypothesis:
    """One online player identity hypothesis maintained across active and dormant intervals."""

    identity_id: int
    identity_label: str
    status: str = "active"                     # "active" or "dormant"
    active_tracklet_id: str | None = None
    associated_tracklets: list[str] = field(default_factory=list)
    birth_ts: float = 0.0
    last_obs_fid: int = 0
    last_obs_ts: float = 0.0
    last_obs_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    last_vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    last_vel_ts: float | None = None
    hist_t: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    hist_xy: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=10))
    # Bayesian categorical team belief (accumulates noisy observable team cues)
    team_log_evidence: dict[str, float] = field(default_factory=dict)
    _cached_map_team: tuple[str | None, float] | None = None
    # Causal visual appearance template (populated ONLY on Level B real broadcast crops)
    appearance_sum: np.ndarray | None = None
    appearance_n: int = 0
    # Provenance & confidence
    identity_confidence: float = 1.0
    provenance: str = "observed_initial_birth"
    n_reassociations: int = 0
    total_obs_frames: int = 0

    def update_team_belief(
        self,
        obs_team: str | None,
        team_vocab: tuple[str, ...],
        assumed_flip_prob: float = 0.08,
    ) -> None:
        if obs_team is None or len(team_vocab) == 0:
            return
        if not self.team_log_evidence:
            for c in team_vocab:
                self.team_log_evidence[c] = 0.0
        eps = float(np.clip(assumed_flip_prob, 1e-3, 0.49))
        n_c = max(len(team_vocab), 2)
        lp_match = math.log(1.0 - eps)
        lp_mismatch = math.log(eps / max(n_c - 1, 1))
        for c in team_vocab:
            self.team_log_evidence[c] = self.team_log_evidence.get(c, 0.0) + (
                lp_match if c == obs_team else lp_mismatch
            )
        # Keep log-evidence centered to avoid float overflow over 45-min halves
        m_val = max(self.team_log_evidence.values())
        for c in self.team_log_evidence:
            self.team_log_evidence[c] = max(self.team_log_evidence[c] - m_val, -12.0)
        self._cached_map_team = None

    def team_posterior(self, team_vocab: tuple[str, ...]) -> dict[str, float]:
        if len(team_vocab) == 0:
            return {}
        if not self.team_log_evidence:
            u = 1.0 / len(team_vocab)
            return {c: u for c in team_vocab}
        vals = np.array([self.team_log_evidence.get(c, -6.0) for c in team_vocab], dtype=np.float64)
        vals = vals - float(np.max(vals))
        ex = np.exp(vals)
        probs = ex / float(np.sum(ex))
        return {c: float(p) for c, p in zip(team_vocab, probs)}

    def map_team(self, team_vocab: tuple[str, ...]) -> tuple[str | None, float]:
        if self._cached_map_team is not None:
            return self._cached_map_team
        post = self.team_posterior(team_vocab)
        if not post:
            res = (None, 0.0)
        else:
            best_c = max(post, key=post.__getitem__)
            res = (best_c, float(post[best_c]))
        self._cached_map_team = res
        return res

    def update_appearance(self, vec: np.ndarray | None, ema_alpha: float = 0.15) -> None:
        if vec is None:
            return
        v = np.asarray(vec, dtype=np.float64)
        nrm = float(np.linalg.norm(v))
        if not np.all(np.isfinite(v)) or nrm < 1e-8:
            return
        v = v / nrm
        if self.appearance_sum is None:
            self.appearance_sum = v.copy()
            self.appearance_n = 1
        else:
            # Causal bounded EMA keeps recent lighting while preserving identity template
            a = max(ema_alpha, 1.0 / (self.appearance_n + 1))
            mixed = (1.0 - a) * self.appearance_sum + a * v
            mn = float(np.linalg.norm(mixed))
            self.appearance_sum = mixed / max(mn, 1e-8)
            self.appearance_n += 1

    def appearance_template(self) -> np.ndarray | None:
        return self.appearance_sum

    def observe(
        self,
        *,
        tracklet_id: str,
        frame_id: int,
        timestamp_s: float,
        xy: np.ndarray,
        obs_team: str | None,
        team_vocab: tuple[str, ...],
        assumed_team_flip_prob: float,
        appearance_vec: np.ndarray | None,
        b2_cfg: B2Config,
    ) -> None:
        xy_arr = np.asarray(xy, dtype=np.float64).copy()
        self.status = "active"
        if self.active_tracklet_id != tracklet_id:
            self.active_tracklet_id = tracklet_id
            if not self.associated_tracklets or self.associated_tracklets[-1] != tracklet_id:
                self.associated_tracklets.append(tracklet_id)
        self.last_obs_fid = int(frame_id)
        self.last_obs_ts = float(timestamp_s)
        self.last_obs_xy = xy_arr
        self.hist_t.append(float(timestamp_s))
        self.hist_xy.append(xy_arr)
        self.total_obs_frames += 1

        # Recompute causal windowed velocity strictly from history within window_s
        if len(self.hist_t) >= 2:
            ts_list = list(self.hist_t)
            xy_list = list(self.hist_xy)
            dt_prev = (float(timestamp_s) - self.last_vel_ts) if self.last_vel_ts is not None else None
            v = _estimate_windowed_velocity(
                ts_list,
                xy_list,
                b2_cfg.window_s,
                b2_cfg.max_speed_mps,
                b2_cfg.max_accel_mps2,
                self.last_vel,
                dt_prev,
            )
            self.last_vel = v
            self.last_vel_ts = float(timestamp_s)
        else:
            self.last_vel = np.zeros(2, dtype=np.float64)
            self.last_vel_ts = float(timestamp_s)

        self.update_team_belief(obs_team, team_vocab, assumed_flip_prob=assumed_team_flip_prob)
        self.update_appearance(appearance_vec)


@dataclass
class DormantPrediction:
    """Causal spatial prediction for one dormant identity hypothesis at timestamp `t`."""

    identity_id: int
    evidence_age_s: float
    b2_mean_xy: np.ndarray
    b2_cov_xy: np.ndarray
    b5_mean_xy: np.ndarray
    b5_cov_xy: np.ndarray
    negev_mean_xy: np.ndarray
    negev_cov_xy: np.ndarray
    n_teammates_used: int
    used_neg_ev: bool


class OnlineIdentityStateManager:
    """Maintains all online identity hypotheses and causal B2/B5/B5_neg_ev dormant predictions."""

    def __init__(
        self,
        *,
        team_vocab: tuple[str, ...],
        b5_cfg: B5Config = B5Config(),
        negev_cfg: NegativeEvidenceConfig = NegativeEvidenceConfig(p_det=0.92, strength=1.0),
        assumed_team_flip_prob: float = 0.08,
        maintain_pair_stats: bool = True,
        max_dormant_age_s: float = 90.0,
        pair_prune_age_s: float = 120.0,
    ) -> None:
        self.team_vocab = tuple(team_vocab)
        self.b5_cfg = b5_cfg
        self.b2_cfg = b5_cfg.b2
        self.negev_cfg = negev_cfg
        self.assumed_team_flip_prob = float(assumed_team_flip_prob)
        self.maintain_pair_stats = bool(maintain_pair_stats)
        self.max_dormant_age_s = float(max_dormant_age_s)
        self.pair_prune_age_s = float(pair_prune_age_s)

        self._next_id: int = 0
        self.identities: dict[int, IdentityHypothesis] = {}
        self.tracklet_to_identity: dict[str, int] = {}
        # Sparse online Welford co-observation pair stats: pair_stats[i][j] = [n, mx, my, m2x, m2y]
        # representing p_i - p_j over past co-observed frames of online identities i and j.
        self._pair_stats: dict[int, dict[int, list[float]]] = {}
        self._last_prune_ts: float = -1e9

    def create_identity(
        self,
        *,
        tracklet_id: str,
        frame_id: int,
        timestamp_s: float,
        xy: np.ndarray,
        obs_team: str | None,
        appearance_vec: np.ndarray | None,
        confidence: float = 1.0,
        provenance: str = "observed_initial_birth",
    ) -> IdentityHypothesis:
        iid = self._next_id
        self._next_id += 1
        hyp = IdentityHypothesis(
            identity_id=iid,
            identity_label=f"ID_{iid:04d}",
            birth_ts=float(timestamp_s),
            identity_confidence=float(confidence),
            provenance=provenance,
        )
        hyp.observe(
            tracklet_id=tracklet_id,
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            xy=xy,
            obs_team=obs_team,
            team_vocab=self.team_vocab,
            assumed_team_flip_prob=self.assumed_team_flip_prob,
            appearance_vec=appearance_vec,
            b2_cfg=self.b2_cfg,
        )
        self.identities[iid] = hyp
        self.tracklet_to_identity[tracklet_id] = iid
        return hyp

    def link_tracklet_to_identity(
        self,
        *,
        identity_id: int,
        tracklet_id: str,
        frame_id: int,
        timestamp_s: float,
        xy: np.ndarray,
        obs_team: str | None,
        appearance_vec: np.ndarray | None,
        confidence: float,
        provenance: str,
    ) -> IdentityHypothesis:
        hyp = self.identities[identity_id]
        # Reset windowed velocity deque on fresh re-entry so pre-gap positions don't bias velocity
        hyp.hist_t.clear()
        hyp.hist_xy.clear()
        hyp.last_vel_ts = None
        hyp.n_reassociations += 1
        hyp.identity_confidence = float(confidence)
        hyp.provenance = provenance
        hyp.observe(
            tracklet_id=tracklet_id,
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            xy=xy,
            obs_team=obs_team,
            team_vocab=self.team_vocab,
            assumed_team_flip_prob=self.assumed_team_flip_prob,
            appearance_vec=appearance_vec,
            b2_cfg=self.b2_cfg,
        )
        self.tracklet_to_identity[tracklet_id] = identity_id
        return hyp

    def mark_missing_dormant(self, active_tracklet_set: set[str], timestamp_s: float) -> None:
        """Transition any identity whose active tracklet is absent at `timestamp_s` to dormant."""
        for hyp in self.identities.values():
            if hyp.status == "active" and hyp.active_tracklet_id not in active_tracklet_set:
                hyp.status = "dormant"
                hyp.active_tracklet_id = None

        # Periodic pruning of stale pair statistics for identities dormant > pair_prune_age_s
        if self.maintain_pair_stats and (timestamp_s - self._last_prune_ts) > 30.0:
            self._last_prune_ts = timestamp_s
            stale_ids = [
                iid
                for iid, h in self.identities.items()
                if h.status == "dormant" and (timestamp_s - h.last_obs_ts) > self.pair_prune_age_s
            ]
            if stale_ids:
                stale_set = set(stale_ids)
                for sid in stale_ids:
                    self._pair_stats.pop(sid, None)
                for d in self._pair_stats.values():
                    for sid in stale_set:
                        d.pop(sid, None)

    def update_coobserved_pair_stats(self, active_ids: list[int]) -> None:
        """Update online Welford relative-offset statistics strictly among currently active identities."""
        if not self.maintain_pair_stats or len(active_ids) < 2:
            return
        # Group active identities by confident MAP team (fallback: group all if no team vocab)
        team_groups: dict[str, list[tuple[int, np.ndarray]]] = {}
        for iid in active_ids:
            hyp = self.identities[iid]
            if len(self.team_vocab) == 0:
                team_groups.setdefault("__ALL__", []).append((iid, hyp.last_obs_xy))
            else:
                t_map, t_conf = hyp.map_team(self.team_vocab)
                if t_map is not None and t_conf >= 0.60:
                    team_groups.setdefault(t_map, []).append((iid, hyp.last_obs_xy))

        for group in team_groups.values():
            m = len(group)
            if m < 2:
                continue
            for a_idx in range(m):
                id_a, xy_a = group[a_idx]
                row_a = self._pair_stats.setdefault(id_a, {})
                ax, ay = float(xy_a[0]), float(xy_a[1])
                for b_idx in range(a_idx + 1, m):
                    id_b, xy_b = group[b_idx]
                    dx = ax - float(xy_b[0])
                    dy = ay - float(xy_b[1])

                    st_ab = row_a.get(id_b)
                    if st_ab is None:
                        row_a[id_b] = [1.0, dx, dy, 0.0, 0.0]
                        self._pair_stats.setdefault(id_b, {})[id_a] = [1.0, -dx, -dy, 0.0, 0.0]
                    else:
                        n_new = st_ab[0] + 1.0
                        dmx = dx - st_ab[1]
                        dmy = dy - st_ab[2]
                        mx_new = st_ab[1] + dmx / n_new
                        my_new = st_ab[2] + dmy / n_new
                        m2x_new = st_ab[3] + dmx * (dx - mx_new)
                        m2y_new = st_ab[4] + dmy * (dy - my_new)
                        st_ab[0] = n_new
                        st_ab[1] = mx_new
                        st_ab[2] = my_new
                        st_ab[3] = m2x_new
                        st_ab[4] = m2y_new

                        st_ba = self._pair_stats.setdefault(id_b, {}).get(id_a)
                        if st_ba is None:
                            self._pair_stats[id_b][id_a] = [n_new, -mx_new, -my_new, m2x_new, m2y_new]
                        else:
                            st_ba[0] = n_new
                            st_ba[1] = -mx_new
                            st_ba[2] = -my_new
                            st_ba[3] = m2x_new
                            st_ba[4] = m2y_new

    def get_eligible_dormant_ids(self, timestamp_s: float) -> list[int]:
        """Return dormant identity IDs within `max_dormant_age_s`."""
        return [
            iid
            for iid, hyp in self.identities.items()
            if hyp.status == "dormant" and 0.0 < (timestamp_s - hyp.last_obs_ts) <= self.max_dormant_age_s
        ]

    def _predict_b2_single(self, hyp: IdentityHypothesis, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
        b2 = self.b2_cfg
        g = b2.damping_gamma
        eff = (1.0 - math.exp(-g * dt_s)) / g if g > 1e-9 else dt_s
        mu_b2 = hyp.last_obs_xy + hyp.last_vel * eff
        var_b2 = (
            b2.obs_sigma_m ** 2
            + (b2.vel_sigma_mps * eff) ** 2
            + b2.q_pos_m2ps2 * (dt_s ** 2)
        )
        cov_b2 = np.diag([var_b2, var_b2])
        return mu_b2, cov_b2

    def _predict_b5_single(
        self,
        hyp: IdentityHypothesis,
        mu_b2: np.ndarray,
        cov_b2: np.ndarray,
        active_by_team: dict[str, list[tuple[int, np.ndarray]]],
        all_active: list[tuple[int, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray, int]:
        cfg = self.b5_cfg
        if not self.maintain_pair_stats or not cfg.use_team_context:
            return mu_b2.copy(), cov_b2.copy(), 0

        row = self._pair_stats.get(hyp.identity_id)
        if not row:
            return mu_b2.copy(), cov_b2.copy(), 0

        if len(self.team_vocab) == 0:
            candidates = all_active
        else:
            t_map, t_conf = hyp.map_team(self.team_vocab)
            if t_map is None or t_conf < 0.60:
                return mu_b2.copy(), cov_b2.copy(), 0
            candidates = active_by_team.get(t_map, [])

        votes_x: list[float] = []
        votes_y: list[float] = []
        w_x: list[float] = []
        w_y: list[float] = []
        var_x_list: list[float] = []
        var_y_list: list[float] = []

        for act_id, act_xy in candidates:
            st = row.get(act_id)
            if st is None or st[0] < cfg.min_pair_obs:
                continue
            n_obs = st[0]
            vx = float(act_xy[0]) + st[1]
            vy = float(act_xy[1]) + st[2]
            s_var_x = max(st[3] / max(n_obs - 1.0, 1.0), cfg.pair_var_floor_m2)
            s_var_y = max(st[4] / max(n_obs - 1.0, 1.0), cfg.pair_var_floor_m2)
            votes_x.append(vx)
            votes_y.append(vy)
            var_x_list.append(s_var_x)
            var_y_list.append(s_var_y)
            w_x.append(1.0 / s_var_x)
            w_y.append(1.0 / s_var_y)

        k_cnt = len(votes_x)
        if k_cnt < cfg.min_teammates:
            return mu_b2.copy(), cov_b2.copy(), k_cnt

        wx = np.asarray(w_x, dtype=np.float64)
        wy = np.asarray(w_y, dtype=np.float64)
        vx_arr = np.asarray(votes_x, dtype=np.float64)
        vy_arr = np.asarray(votes_y, dtype=np.float64)
        wx_norm = wx / float(np.sum(wx))
        wy_norm = wy / float(np.sum(wy))

        mu_tx = float(np.sum(wx_norm * vx_arr))
        mu_ty = float(np.sum(wy_norm * vy_arr))
        base_vx = float(np.sum(wx_norm * np.asarray(var_x_list, dtype=np.float64)))
        base_vy = float(np.sum(wy_norm * np.asarray(var_y_list, dtype=np.float64)))
        disp_vx = float(np.sum(wx_norm * ((vx_arr - mu_tx) ** 2)))
        disp_vy = float(np.sum(wy_norm * ((vy_arr - mu_ty) ** 2)))
        small_pen = cfg.few_teammates_var_m2 / float(k_cnt)
        var_tx = base_vx + disp_vx + small_pen
        var_ty = base_vy + disp_vy + small_pen

        # Exact Week 4 tempered PoG fusion with B2
        p_b2_x = 1.0 / float(cov_b2[0, 0])
        p_b2_y = 1.0 / float(cov_b2[1, 1])
        p_tx = cfg.lambda_team / var_tx
        p_ty = cfg.lambda_team / var_ty

        post_vx = 1.0 / (p_b2_x + p_tx)
        post_vy = 1.0 / (p_b2_y + p_ty)
        post_mx = post_vx * (p_b2_x * float(mu_b2[0]) + p_tx * mu_tx)
        post_my = post_vy * (p_b2_y * float(mu_b2[1]) + p_ty * mu_ty)

        return (
            np.array([post_mx, post_my], dtype=np.float64),
            _sym_psd(np.diag([post_vx, post_vy])),
            k_cnt,
        )

    def _build_active_team_groups(
        self,
        active_ids: list[int],
        active_xy_override: dict[int, np.ndarray] | None = None,
    ) -> tuple[dict[str, list[tuple[int, np.ndarray]]], list[tuple[int, np.ndarray]]]:
        active_by_team: dict[str, list[tuple[int, np.ndarray]]] = {}
        all_active: list[tuple[int, np.ndarray]] = []
        for aid in active_ids:
            ah = self.identities[aid]
            xy = active_xy_override[aid] if (active_xy_override is not None and aid in active_xy_override) else ah.last_obs_xy
            all_active.append((aid, xy))
            if len(self.team_vocab) > 0:
                tm, tc = ah.map_team(self.team_vocab)
                if tm is not None and tc >= 0.60:
                    active_by_team.setdefault(tm, []).append((aid, xy))
        return active_by_team, all_active

    def _b2_var_scalar(self, dt_s: float) -> float:
        b2 = self.b2_cfg
        g = b2.damping_gamma
        eff = (1.0 - math.exp(-g * dt_s)) / g if g > 1e-9 else dt_s
        return float(
            b2.obs_sigma_m ** 2
            + (b2.vel_sigma_mps * eff) ** 2
            + b2.q_pos_m2ps2 * (dt_s ** 2)
        )

    def predict_dormant_batch(
        self,
        *,
        dormant_ids: list[int],
        timestamp_s: float,
        active_ids: list[int],
        est_camera: EstimatedCameraObservation | None,
        use_b5: bool = True,
        use_neg_ev: bool = True,
        one_step_prop_var_m2: float = 0.0,
    ) -> dict[int, DormantPrediction]:
        """Compute causal B2, B5, and optional non-recursive Week 5 negative-evidence predictions at `timestamp_s`.

        Intended for downstream off-screen spatial evaluation at frame `t` (when D_t=0 and `est_camera`
        is at frame `t`, with `one_step_prop_var_m2=0.0`). For temporally aligned re-entry prediction
        from last unobserved frame `t_prev` -> re-entry frame `t`, use `predict_dormant_for_reentry()`.
        """
        if not dormant_ids:
            return {}

        active_by_team, all_active = self._build_active_team_groups(active_ids)

        m = len(dormant_ids)
        b2_means = np.zeros((m, 2), dtype=np.float64)
        b2_covs = np.zeros((m, 2, 2), dtype=np.float64)
        b5_means = np.zeros((m, 2), dtype=np.float64)
        b5_covs = np.zeros((m, 2, 2), dtype=np.float64)
        ages = np.zeros(m, dtype=np.float64)
        k_teammates = np.zeros(m, dtype=np.int32)

        for idx, iid in enumerate(dormant_ids):
            hyp = self.identities[iid]
            dt_s = max(float(timestamp_s - hyp.last_obs_ts), 1e-3)
            ages[idx] = dt_s
            m2, c2 = self._predict_b2_single(hyp, dt_s)
            b2_means[idx] = m2
            b2_covs[idx] = c2
            if use_b5:
                m5, c5, k_t = self._predict_b5_single(hyp, m2, c2, active_by_team, all_active)
            else:
                m5, c5, k_t = m2.copy(), c2.copy(), 0
            b5_means[idx] = m5
            b5_covs[idx] = c5
            k_teammates[idx] = k_t

        ne_means = b5_means.copy()
        ne_covs = b5_covs.copy()
        applied_ne = False

        if use_neg_ev and est_camera is not None:
            h_batch = np.repeat(est_camera.est_homography_pitch_to_img[None, :, :], m, axis=0)
            ne_out = update_batch_gaussians_with_negative_evidence(
                means_prior=b5_means,
                covs_prior=b5_covs,
                H_est_batch=h_batch,
                sigma_u=float(est_camera.boundary_sigma_u),
                sigma_v=float(est_camera.boundary_sigma_v),
                cfg=self.negev_cfg,
                ys_eval=None,
                compute_hdr=False,
            )
            ne_means = np.asarray(ne_out["mean_post"], dtype=np.float64)
            ne_covs = np.asarray(ne_out["cov_post"], dtype=np.float64)
            if one_step_prop_var_m2 > 0.0:
                ne_covs = ne_covs + one_step_prop_var_m2 * np.eye(2, dtype=np.float64)[None, :, :]
            applied_ne = True

        out: dict[int, DormantPrediction] = {}
        for idx, iid in enumerate(dormant_ids):
            out[iid] = DormantPrediction(
                identity_id=iid,
                evidence_age_s=float(ages[idx]),
                b2_mean_xy=b2_means[idx],
                b2_cov_xy=b2_covs[idx],
                b5_mean_xy=b5_means[idx],
                b5_cov_xy=b5_covs[idx],
                negev_mean_xy=ne_means[idx],
                negev_cov_xy=ne_covs[idx],
                n_teammates_used=int(k_teammates[idx]),
                used_neg_ev=applied_ne,
            )
        return out

    def predict_dormant_for_reentry(
        self,
        *,
        dormant_ids: list[int],
        reentry_timestamp_s: float,
        active_ids_now: list[int],
        prev_timestamp_s: float | None,
        prev_active_ids: list[int],
        prev_active_xy: dict[int, np.ndarray],
        prev_est_camera: EstimatedCameraObservation | None,
        use_b5: bool = True,
        use_neg_ev: bool = True,
    ) -> dict[int, DormantPrediction]:
        """Temporally consistent 3-step causal re-entry prediction from last unobserved frame `t_prev` -> `t`.

        Ordering (zero double-counting of B2 process variance, exact camera/state timestamp alignment):
        1. Predict dormant prior (`B2` / `B5`) at `t_prev` using ONLY `prev_active_xy` from `t_prev`.
        2. Apply Week 5 current-frame non-recursive negative-observation likelihood using `prev_est_camera`
           at `t_prev` (strictly matched to `t_prev`, zero future camera peek!).
        3. Propagate posterior from `t_prev` -> `reentry_timestamp_s` through the exact incremental B2
           damped-CV displacement and exact incremental B2 variance `var_B2(age_t) - var_B2(age_prev)`.
           Identity check: when `strength=0` and `use_b5=False`, reproduces `B2(t)` bit-for-bit!
        """
        if not dormant_ids:
            return {}

        # Always compute exact causal B2(t) and B5(t) at reentry_timestamp_s (using current active teammates at t)
        active_now_by_team, all_active_now = self._build_active_team_groups(active_ids_now)
        prev_by_team, all_active_prev = self._build_active_team_groups(prev_active_ids, active_xy_override=prev_active_xy)

        m = len(dormant_ids)
        b2_means_t = np.zeros((m, 2), dtype=np.float64)
        b2_covs_t = np.zeros((m, 2, 2), dtype=np.float64)
        b5_means_t = np.zeros((m, 2), dtype=np.float64)
        b5_covs_t = np.zeros((m, 2, 2), dtype=np.float64)
        ages_t = np.zeros(m, dtype=np.float64)
        k_teammates_t = np.zeros(m, dtype=np.int32)

        # Indices eligible for temporally aligned t_prev negative-evidence filtering
        ne_eligible_idx: list[int] = []
        prior_prev_means: list[np.ndarray] = []
        prior_prev_covs: list[np.ndarray] = []
        delta_means: list[np.ndarray] = []
        delta_vars: list[float] = []

        g = self.b2_cfg.damping_gamma
        for idx, iid in enumerate(dormant_ids):
            hyp = self.identities[iid]
            age_t = max(float(reentry_timestamp_s - hyp.last_obs_ts), 1e-3)
            ages_t[idx] = age_t
            m2_t, c2_t = self._predict_b2_single(hyp, age_t)
            b2_means_t[idx] = m2_t
            b2_covs_t[idx] = c2_t
            if use_b5:
                m5_t, c5_t, kt_t = self._predict_b5_single(hyp, m2_t, c2_t, active_now_by_team, all_active_now)
            else:
                m5_t, c5_t, kt_t = m2_t.copy(), c2_t.copy(), 0
            b5_means_t[idx] = m5_t
            b5_covs_t[idx] = c5_t
            k_teammates_t[idx] = kt_t

            # Check if hyp was already unobserved at prev_timestamp_s (age_prev > 0) and prev_est_camera exists
            if (
                use_neg_ev
                and prev_est_camera is not None
                and prev_timestamp_s is not None
                and prev_timestamp_s > hyp.last_obs_ts + 1e-6
                and reentry_timestamp_s > prev_timestamp_s + 1e-6
            ):
                age_prev = float(prev_timestamp_s - hyp.last_obs_ts)
                m2_p, c2_p = self._predict_b2_single(hyp, age_prev)
                if use_b5:
                    m5_p, c5_p, _ = self._predict_b5_single(hyp, m2_p, c2_p, prev_by_team, all_active_prev)
                else:
                    m5_p, c5_p = m2_p, c2_p

                # Exact incremental damped-CV mean displacement & variance growth over [age_prev, age_t]
                eff_t = (1.0 - math.exp(-g * age_t)) / g if g > 1e-9 else age_t
                eff_p = (1.0 - math.exp(-g * age_prev)) / g if g > 1e-9 else age_prev
                d_mu = hyp.last_vel * (eff_t - eff_p)
                d_var = max(0.0, self._b2_var_scalar(age_t) - self._b2_var_scalar(age_prev))

                ne_eligible_idx.append(idx)
                prior_prev_means.append(m5_p)
                prior_prev_covs.append(c5_p)
                delta_means.append(d_mu)
                delta_vars.append(d_var)

        ne_means_t = b5_means_t.copy()
        ne_covs_t = b5_covs_t.copy()
        used_ne_flags = [False] * m

        if ne_eligible_idx and prev_est_camera is not None:
            k_el = len(ne_eligible_idx)
            mp_arr = np.vstack(prior_prev_means)
            cp_arr = np.stack(prior_prev_covs, axis=0)
            h_batch = np.repeat(prev_est_camera.est_homography_pitch_to_img[None, :, :], k_el, axis=0)
            ne_out = update_batch_gaussians_with_negative_evidence(
                means_prior=mp_arr,
                covs_prior=cp_arr,
                H_est_batch=h_batch,
                sigma_u=float(prev_est_camera.boundary_sigma_u),
                sigma_v=float(prev_est_camera.boundary_sigma_v),
                cfg=self.negev_cfg,
                ys_eval=None,
                compute_hdr=False,
            )
            post_m_prev = np.asarray(ne_out["mean_post"], dtype=np.float64)
            post_c_prev = np.asarray(ne_out["cov_post"], dtype=np.float64)
            eye2 = np.eye(2, dtype=np.float64)
            for local_i, orig_idx in enumerate(ne_eligible_idx):
                ne_means_t[orig_idx] = post_m_prev[local_i] + delta_means[local_i]
                ne_covs_t[orig_idx] = _sym_psd(post_c_prev[local_i] + delta_vars[local_i] * eye2)
                used_ne_flags[orig_idx] = True

        out: dict[int, DormantPrediction] = {}
        for idx, iid in enumerate(dormant_ids):
            out[iid] = DormantPrediction(
                identity_id=iid,
                evidence_age_s=float(ages_t[idx]),
                b2_mean_xy=b2_means_t[idx],
                b2_cov_xy=b2_covs_t[idx],
                b5_mean_xy=b5_means_t[idx],
                b5_cov_xy=b5_covs_t[idx],
                negev_mean_xy=ne_means_t[idx],
                negev_cov_xy=ne_covs_t[idx],
                n_teammates_used=int(k_teammates_t[idx]),
                used_neg_ev=used_ne_flags[idx],
            )
        return out
