"""Week 6 probabilistic re-entry association baselines (R0–R5) & causal online runner.

Baselines:
- R0_no_reentry: Never links re-entering tracklets; every new tracklet starts a new identity.
- R1_nearest_position: Greedy nearest Euclidean distance to B2 predicted position (kinematic gate).
- R2_mahalanobis_b5_negev: Greedy Mahalanobis distance under B5 + Week 5 negative-evidence predictive Gaussian.
- R3_team_context_aware: Greedy log-likelihood combining B5_neg_ev spatial density, kinematic plausibility,
  and noisy probabilistic team compatibility (no explicit unknown-posterior abstention).
- R4_probabilistic_unknown: Independent Bayesian posterior P(I_j | T_k, H_t) with explicit null
  hypothesis I_unknown and calibrated abstention threshold tau_accept.
- R5_global_bipartite: Global 1-to-1 MAP Hungarian assignment + exact/Sinkhorn JPDA-style bipartite
  marginal posterior over competing simultaneous re-entries, with explicit I_unknown abstention.
- R5_global_bipartite_app (Level B ONLY): Adds causal real-image appearance log-likelihood when
  genuine broadcast image crops exist (strictly disabled on Level A).

STRICT NON-LEAKAGE:
Consumes ONLY `FragmentedPeriodStream`. Never reads persistent `entity_ids`, `FragmentationGroundTruth`,
future frames, exact camera polygons, or ground-truth visibility categories.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np
from scipy.optimize import linear_sum_assignment

from baselines.context import B5Config
from baselines.negative_evidence import NegativeEvidenceConfig
from identity.dormant_state import (
    DormantPrediction,
    IdentityHypothesis,
    OnlineIdentityStateManager,
)
from identity.fragmentation import AnonymousFrameObservation, FragmentedPeriodStream


@dataclass(frozen=True)
class AssociationConfig:
    """Configuration for one Week 6 re-entry association method."""

    method_id: str = "R5_global_bipartite"
    mode: str = "R5"                        # "R0", "R1", "R2", "R3", "R4", "R5"
    spatial_prior: str = "b5_negev"         # "b2", "b5", "b5_negev"
    use_team_cue: bool = True
    assumed_team_flip_prob: float = 0.08    # Soft probabilistic team error rate (never hard filter!)
    use_appearance_cue: bool = False        # Strictly False on Level A; True ONLY on Level B real crops
    appearance_beta: float = 8.0            # Log-likelihood weight for cosine similarity (Level B only)
    appearance_neutral_cos: float = 0.65    # Neutral cosine baseline relative to I_unknown
    # Gating & prior parameters (tuned strictly on DFL training folds for R4/R5)
    r1_base_gate_m: float = 4.0
    r1_speed_gate_m_s: float = 8.5
    r2_maha_sq_gate: float = 16.0           # ~99.97% chi2(2) gate
    r3_ll_margin_over_bg: float = 0.0       # Minimum log-likelihood over uniform background
    unknown_log_prior: float = -1.5         # Log prior weight of I_unknown vs each dormant hypothesis
    tau_accept: float = 0.65                # Minimum posterior P(I_j | T_k, H_t) to accept (else abstain)
    soft_speed_limit_m_s: float = 10.5
    hard_speed_limit_m_s: float = 16.0
    min_spatial_var_m2: float = 1.5
    one_step_prop_var_m2: float = 0.36      # (3.0 m/s * 0.2 s)^2
    max_dormant_age_s: float = 90.0
    b5_cfg: B5Config = B5Config()
    negev_cfg: NegativeEvidenceConfig = NegativeEvidenceConfig(p_det=0.92, strength=1.0)


DEFAULT_ASSOCIATION_CONFIGS: dict[str, AssociationConfig] = {
    "R0_no_reentry": AssociationConfig(
        method_id="R0_no_reentry",
        mode="R0",
        spatial_prior="b2",
        use_team_cue=False,
    ),
    "R1_nearest_position": AssociationConfig(
        method_id="R1_nearest_position",
        mode="R1",
        spatial_prior="b2",
        use_team_cue=False,
    ),
    "R2_mahalanobis_b5_negev": AssociationConfig(
        method_id="R2_mahalanobis_b5_negev",
        mode="R2",
        spatial_prior="b5_negev",
        use_team_cue=False,
    ),
    "R3_team_context_aware": AssociationConfig(
        method_id="R3_team_context_aware",
        mode="R3",
        spatial_prior="b5_negev",
        use_team_cue=True,
    ),
    "R4_probabilistic_unknown": AssociationConfig(
        method_id="R4_probabilistic_unknown",
        mode="R4",
        spatial_prior="b5_negev",
        use_team_cue=True,
        unknown_log_prior=-1.5,
        tau_accept=0.65,
    ),
    "R5_global_bipartite": AssociationConfig(
        method_id="R5_global_bipartite",
        mode="R5",
        spatial_prior="b5_negev",
        use_team_cue=True,
        unknown_log_prior=-1.5,
        tau_accept=0.65,
    ),
}


@dataclass
class AssociationDecisionRecord:
    """Complete causal decision record emitted at each anonymous tracklet birth."""

    tracklet_id: str
    frame_index: int
    frame_id: int
    timestamp_s: float
    obs_xy: tuple[float, float]
    obs_team: str | None
    n_dormant_candidates: int
    n_simultaneous_births: int
    decision: str                           # "associated", "abstained_unknown", "new_no_candidates"
    assigned_identity_id: int               # Final online identity ID linked to this tracklet
    matched_dormant_identity_id: int | None # None if new/abstained; else existing dormant ID
    matched_parent_tracklet_id: str | None  # Most recent tracklet of the matched dormant ID
    assigned_prob: float                    # Posterior probability of matched dormant ID (or P(unk))
    unknown_prob: float                     # Posterior P(I_unknown | T_k, H_t)
    top_candidates: list[tuple[int, str, float]]  # Up to top-5 [(identity_id, last_tracklet_id, prob)]
    best_candidate_identity_id: int | None
    best_candidate_parent_tracklet_id: str | None
    best_candidate_prob: float
    best_candidate_dist_m: float | None
    best_candidate_maha: float | None


@dataclass
class DownstreamSpatialRecord:
    """One causal dormant full-pitch prediction emitted for downstream spatial evaluation."""

    frame_index: int
    frame_id: int
    timestamp_s: float
    identity_id: int
    anchor_tracklet_id: str                 # Most recent tracklet observed by this online identity
    evidence_age_s: float
    b2_mean_xy: np.ndarray
    b2_cov_xy: np.ndarray
    b5_mean_xy: np.ndarray
    b5_cov_xy: np.ndarray
    negev_mean_xy: np.ndarray
    negev_cov_xy: np.ndarray
    n_teammates_used: int
    n_reassociations: int


@dataclass
class PeriodAssociationOutput:
    """Complete output of running one online association baseline over one fragmented period."""

    method_id: str
    decisions: list[AssociationDecisionRecord]
    tracklet_to_assigned_identity: dict[str, int]
    identity_to_tracklets: dict[int, list[str]]
    duplicate_assignments_same_frame: int
    downstream_spatial: list[DownstreamSpatialRecord]


def _gaussian_logpdf_2d(y: np.ndarray, mu: np.ndarray, cov: np.ndarray, min_var: float) -> tuple[float, float]:
    """Return (log N(y; mu, cov_reg), mahalanobis_sq)."""
    c = cov.copy()
    c[0, 0] = max(float(c[0, 0]), min_var)
    c[1, 1] = max(float(c[1, 1]), min_var)
    det = float(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0])
    if det <= 1e-9:
        c = np.diag([max(float(c[0, 0]), min_var), max(float(c[1, 1]), min_var)])
        det = float(c[0, 0] * c[1, 1])
    inv_det = 1.0 / det
    d0 = float(y[0] - mu[0])
    d1 = float(y[1] - mu[1])
    maha_sq = inv_det * (c[1, 1] * d0 * d0 - 2.0 * c[0, 1] * d0 * d1 + c[0, 0] * d1 * d1)
    maha_sq = max(float(maha_sq), 0.0)
    ll = -math.log(2.0 * math.pi) - 0.5 * math.log(det) - 0.5 * maha_sq
    return ll, maha_sq


def _select_pred_mean_cov(pred: DormantPrediction, spatial_prior: str) -> tuple[np.ndarray, np.ndarray]:
    if spatial_prior == "b2":
        return pred.b2_mean_xy, pred.b2_cov_xy
    if spatial_prior == "b5":
        return pred.b5_mean_xy, pred.b5_cov_xy
    return pred.negev_mean_xy, pred.negev_cov_xy


def _score_candidate_loglik(
    *,
    obs_xy: np.ndarray,
    obs_team: str | None,
    obs_app: np.ndarray | None,
    hyp: IdentityHypothesis,
    pred: DormantPrediction,
    team_vocab: tuple[str, ...],
    cfg: AssociationConfig,
) -> tuple[float, float, float]:
    """Compute unnormalized log-evidence l_{k,j}, Euclidean distance, and Mahalanobis distance."""
    mu, cov = _select_pred_mean_cov(pred, cfg.spatial_prior)
    dist_m = float(np.linalg.norm(obs_xy - mu))
    ll_spatial, maha_sq = _gaussian_logpdf_2d(obs_xy, mu, cov, cfg.min_spatial_var_m2)
    maha = math.sqrt(maha_sq)

    # Kinematic speed plausibility from last observed position
    dt_s = max(pred.evidence_age_s, 0.2)
    disp_last = float(np.linalg.norm(obs_xy - hyp.last_obs_xy))
    v_req = disp_last / dt_s
    if dt_s >= 0.8 and v_req > cfg.hard_speed_limit_m_s:
        ll_kin = -40.0
    elif v_req > cfg.soft_speed_limit_m_s:
        excess = (v_req - cfg.soft_speed_limit_m_s) / 1.5
        ll_kin = -0.5 * excess * excess
    else:
        ll_kin = 0.0

    # Noisy probabilistic team compatibility (never a hard filter!)
    ll_team = 0.0
    if cfg.use_team_cue and obs_team is not None and len(team_vocab) >= 2:
        post_t = hyp.team_posterior(team_vocab)
        p_same = float(post_t.get(obs_team, 1.0 / len(team_vocab)))
        eps = float(np.clip(cfg.assumed_team_flip_prob, 1e-3, 0.49))
        p_obs = (1.0 - eps) * p_same + (eps / max(len(team_vocab) - 1, 1)) * (1.0 - p_same)
        ll_team = math.log(max(p_obs, 1e-6))

    # Real image appearance compatibility (Level B ONLY; identically 0.0 on Level A!)
    ll_app = 0.0
    if cfg.use_appearance_cue and obs_app is not None:
        tmpl = hyp.appearance_template()
        if tmpl is not None:
            v = np.asarray(obs_app, dtype=np.float64)
            vn = float(np.linalg.norm(v))
            if vn > 1e-8 and np.all(np.isfinite(v)):
                cos_sim = float(np.clip(np.dot(v / vn, tmpl), -1.0, 1.0))
                ll_app = cfg.appearance_beta * (cos_sim - cfg.appearance_neutral_cos)

    # Mild temporal hazard decay (longer absences have slightly lower prior re-entry probability per step)
    ll_age = -0.015 * min(dt_s, 60.0)
    return ll_spatial + ll_kin + ll_team + ll_app + ll_age, dist_m, maha


def _unknown_loglik(
    *,
    pitch_area_m2: float,
    obs_team: str | None,
    team_vocab: tuple[str, ...],
    cfg: AssociationConfig,
) -> float:
    ll_bg = -math.log(max(pitch_area_m2, 1.0))
    ll_team_bg = 0.0
    if cfg.use_team_cue and obs_team is not None and len(team_vocab) >= 2:
        ll_team_bg = -math.log(float(len(team_vocab)))
    return cfg.unknown_log_prior + ll_bg + ll_team_bg


def _compute_jpda_bipartite_marginals(
    ll_matrix: np.ndarray,
    unk_ll: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (for components K<=6) or Sinkhorn bipartite marginal probabilities.

    Args:
        ll_matrix: (K, M) log-likelihoods of matching tracklet k to dormant identity j.
        unk_ll: (K,) log-likelihood of tracklet k being I_unknown.

    Returns:
        marg_match: (K, M) marginal probabilities P(I_j | T_k, H_t)
        marg_unk: (K,) marginal probabilities P(I_unknown | T_k, H_t)
    """
    k_n, m_n = ll_matrix.shape
    marg_match = np.zeros((k_n, m_n), dtype=np.float64)
    marg_unk = np.zeros(k_n, dtype=np.float64)

    if k_n == 0:
        return marg_match, marg_unk
    if m_n == 0:
        marg_unk[:] = 1.0
        return marg_match, marg_unk

    # Prune negligible edges (> 14 nats below each row's best option) to decompose into independent components
    row_max = np.maximum(np.max(ll_matrix, axis=1), unk_ll)
    active_edges: list[list[int]] = []
    for k in range(k_n):
        cands = [j for j in range(m_n) if ll_matrix[k, j] >= row_max[k] - 14.0]
        # Keep top 5 candidates per tracklet for tractability
        if len(cands) > 5:
            cands.sort(key=lambda j: -float(ll_matrix[k, j]))
            cands = cands[:5]
        active_edges.append(cands)

    # Connected components over tracklets sharing any candidate dormant identity
    visited = [False] * k_n
    for start_k in range(k_n):
        if visited[start_k]:
            continue
        comp_k: list[int] = []
        queue = [start_k]
        visited[start_k] = True
        while queue:
            cur = queue.pop()
            comp_k.append(cur)
            cur_set = set(active_edges[cur])
            if not cur_set:
                continue
            for nxt in range(k_n):
                if not visited[nxt] and (cur_set.intersection(active_edges[nxt])):
                    visited[nxt] = True
                    queue.append(nxt)

        if len(comp_k) == 1:
            k = comp_k[0]
            cands = active_edges[k]
            scores = [float(unk_ll[k])] + [float(ll_matrix[k, j]) for j in cands]
            mx = max(scores)
            ex = np.exp(np.array(scores, dtype=np.float64) - mx)
            z = float(np.sum(ex))
            marg_unk[k] = float(ex[0] / z)
            for idx, j in enumerate(cands):
                marg_match[k, j] = float(ex[idx + 1] / z)
        elif len(comp_k) <= 6:
            # Exact enumeration of valid 1-to-1 joint matchings within connected component!
            comp_k.sort()
            kc = len(comp_k)
            # Shift each row by its row_max for numerical stability (cancels in ratio!)
            row_shifts = [float(row_max[k]) for k in comp_k]
            opts_per_row: list[list[tuple[int, float]]] = []
            for local_i, k in enumerate(comp_k):
                sh = row_shifts[local_i]
                row_opts = [(-1, float(unk_ll[k]) - sh)]
                for j in active_edges[k]:
                    row_opts.append((j, float(ll_matrix[k, j]) - sh))
                opts_per_row.append(row_opts)

            # Accumulate log-weights in linear space safely (max sum <= 0 because of row_shifts!)
            total_w = 0.0
            unk_acc = np.zeros(kc, dtype=np.float64)
            match_acc: list[dict[int, float]] = [{} for _ in range(kc)]
            used_j: set[int] = set()
            chosen: list[int] = [-1] * kc

            def _dfs(pos: int, acc_ll: float) -> None:
                nonlocal total_w
                if pos == kc:
                    w = math.exp(max(acc_ll, -700.0))
                    total_w += w
                    for li in range(kc):
                        cj = chosen[li]
                        if cj == -1:
                            unk_acc[li] += w
                        else:
                            match_acc[li][cj] = match_acc[li].get(cj, 0.0) + w
                    return
                for j, lval in opts_per_row[pos]:
                    if j != -1 and j in used_j:
                        continue
                    if j != -1:
                        used_j.add(j)
                    chosen[pos] = j
                    _dfs(pos + 1, acc_ll + lval)
                    if j != -1:
                        used_j.remove(j)

            _dfs(0, 0.0)
            if total_w <= 0.0:
                for k in comp_k:
                    marg_unk[k] = 1.0
            else:
                for li, k in enumerate(comp_k):
                    marg_unk[k] = float(unk_acc[li] / total_w)
                    for j, wv in match_acc[li].items():
                        marg_match[k, j] = float(wv / total_w)
        else:
            # Sinkhorn-Knopp doubly-stochastic approximation on (Kc x (Mc + Kc)) for rare large components
            comp_k.sort()
            comp_j = sorted({j for k in comp_k for j in active_edges[k]})
            kc = len(comp_k)
            mc = len(comp_j)
            j_to_col = {j: idx for idx, j in enumerate(comp_j)}
            mat = np.zeros((kc, mc + kc), dtype=np.float64)
            for li, k in enumerate(comp_k):
                sh = float(row_max[k])
                mat[li, mc + li] = math.exp(max(float(unk_ll[k]) - sh, -700.0))
                for j in active_edges[k]:
                    mat[li, j_to_col[j]] = math.exp(max(float(ll_matrix[k, j]) - sh, -700.0))
            for _ in range(25):
                # Normalize rows to sum to 1
                rs = np.sum(mat, axis=1, keepdims=True)
                mat = mat / np.maximum(rs, 1e-12)
                # Cap each dormant column sum <= 1 (representing 1-to-1 mutual exclusion!)
                cs = np.sum(mat[:, :mc], axis=0)
                over = cs > 1.0
                if np.any(over):
                    mat[:, :mc][:, over] /= cs[over][None, :]
            rs = np.sum(mat, axis=1, keepdims=True)
            mat = mat / np.maximum(rs, 1e-12)
            for li, k in enumerate(comp_k):
                marg_unk[k] = float(mat[li, mc + li])
                for j in comp_j:
                    marg_match[k, j] = float(mat[li, j_to_col[j]])

    return marg_match, marg_unk


def run_online_association_period(
    stream: FragmentedPeriodStream,
    cfg: AssociationConfig,
    *,
    collect_downstream_spatial: bool = False,
    downstream_eval_stride: int = 10,
    downstream_max_age_s: float = 10.0,
) -> PeriodAssociationOutput:
    """Execute one causal online identity-association baseline across a fragmented period stream."""
    need_pairs = (cfg.spatial_prior in ("b5", "b5_negev")) or collect_downstream_spatial
    mgr = OnlineIdentityStateManager(
        team_vocab=stream.known_team_vocab,
        b5_cfg=cfg.b5_cfg,
        negev_cfg=cfg.negev_cfg,
        assumed_team_flip_prob=cfg.assumed_team_flip_prob,
        maintain_pair_stats=need_pairs,
        max_dormant_age_s=cfg.max_dormant_age_s,
    )

    pitch_area = stream.pitch_length_m * stream.pitch_width_m
    decisions: list[AssociationDecisionRecord] = []
    downstream_spatial: list[DownstreamSpatialRecord] = []
    duplicate_assignments_same_frame = 0
    prev_est_cam = None

    for frame in stream.frames:
        t_idx = frame.frame_index
        fid = frame.frame_id
        ts = frame.timestamp_s
        tids = frame.tracklet_ids
        pts = frame.positions_xy
        teams = frame.noisy_team_ids
        apps = frame.appearance_vecs

        active_set = set(tids)
        # 1. Mark any identity whose active tracklet disappeared as dormant BEFORE handling new births
        mgr.mark_missing_dormant(active_set, ts)

        # 2. Separate continuing tracklets from newly appearing anonymous tracklets
        continuing_indices: list[int] = []
        birth_indices: list[int] = []
        for idx, tid in enumerate(tids):
            if tid in mgr.tracklet_to_identity:
                continuing_indices.append(idx)
            else:
                birth_indices.append(idx)

        # 3. Update continuing tracklets first (strictly causal at timestamp `ts`)
        active_ids_now: list[int] = []
        for idx in continuing_indices:
            tid = tids[idx]
            iid = mgr.tracklet_to_identity[tid]
            app_v = apps[idx] if apps is not None else None
            mgr.identities[iid].observe(
                tracklet_id=tid,
                frame_id=fid,
                timestamp_s=ts,
                xy=pts[idx],
                obs_team=teams[idx],
                team_vocab=stream.known_team_vocab,
                assumed_team_flip_prob=cfg.assumed_team_flip_prob,
                appearance_vec=app_v,
                b2_cfg=cfg.b5_cfg.b2,
            )
            active_ids_now.append(iid)

        # 4. Handle newly appearing anonymous tracklets at frame `ts`
        if birth_indices:
            dormant_ids = mgr.get_eligible_dormant_ids(ts) if cfg.mode != "R0" else []
            k_n = len(birth_indices)
            m_n = len(dormant_ids)

            if cfg.mode == "R0" or m_n == 0:
                for b_idx in birth_indices:
                    tid = tids[b_idx]
                    app_v = apps[b_idx] if apps is not None else None
                    hyp = mgr.create_identity(
                        tracklet_id=tid,
                        frame_id=fid,
                        timestamp_s=ts,
                        xy=pts[b_idx],
                        obs_team=teams[b_idx],
                        appearance_vec=app_v,
                        confidence=1.0,
                        provenance="observed_initial_birth" if m_n == 0 else "R0_unassociated_new_id",
                    )
                    active_ids_now.append(hyp.identity_id)
                    decisions.append(
                        AssociationDecisionRecord(
                            tracklet_id=tid,
                            frame_index=t_idx,
                            frame_id=fid,
                            timestamp_s=ts,
                            obs_xy=(float(pts[b_idx, 0]), float(pts[b_idx, 1])),
                            obs_team=teams[b_idx],
                            n_dormant_candidates=m_n,
                            n_simultaneous_births=k_n,
                            decision="new_no_candidates" if m_n == 0 else "abstained_unknown",
                            assigned_identity_id=hyp.identity_id,
                            matched_dormant_identity_id=None,
                            matched_parent_tracklet_id=None,
                            assigned_prob=1.0,
                            unknown_prob=1.0,
                            top_candidates=[],
                            best_candidate_identity_id=None,
                            best_candidate_parent_tracklet_id=None,
                            best_candidate_prob=0.0,
                            best_candidate_dist_m=None,
                            best_candidate_maha=None,
                        )
                    )
            else:
                # Predict dormant distributions causally (using prev_est_cam for B5_neg_ev at t-dt + 1-step diffusion!)
                preds = mgr.predict_dormant_batch(
                    dormant_ids=dormant_ids,
                    timestamp_s=ts,
                    active_ids=active_ids_now,
                    est_camera=prev_est_cam if cfg.spatial_prior == "b5_negev" else None,
                    use_b5=(cfg.spatial_prior in ("b5", "b5_negev")),
                    use_neg_ev=(cfg.spatial_prior == "b5_negev"),
                    one_step_prop_var_m2=cfg.one_step_prop_var_m2,
                )

                # Build score matrices (K x M)
                ll_mat = np.full((k_n, m_n), -1e6, dtype=np.float64)
                dist_mat = np.full((k_n, m_n), float("inf"), dtype=np.float64)
                maha_mat = np.full((k_n, m_n), float("inf"), dtype=np.float64)
                unk_ll = np.zeros(k_n, dtype=np.float64)

                for li, b_idx in enumerate(birth_indices):
                    xy_k = pts[b_idx]
                    team_k = teams[b_idx]
                    app_k = apps[b_idx] if apps is not None else None
                    unk_ll[li] = _unknown_loglik(
                        pitch_area_m2=pitch_area,
                        obs_team=team_k,
                        team_vocab=stream.known_team_vocab,
                        cfg=cfg,
                    )
                    for lj, did in enumerate(dormant_ids):
                        ll_v, d_m, mh = _score_candidate_loglik(
                            obs_xy=xy_k,
                            obs_team=team_k,
                            obs_app=app_k,
                            hyp=mgr.identities[did],
                            pred=preds[did],
                            team_vocab=stream.known_team_vocab,
                            cfg=cfg,
                        )
                        ll_mat[li, lj] = ll_v
                        dist_mat[li, lj] = d_m
                        maha_mat[li, lj] = mh

                # Compute posterior probabilities & discrete decisions according to method mode
                chosen_dormant_col: list[int | None] = [None] * k_n
                marg_match = np.zeros((k_n, m_n), dtype=np.float64)
                marg_unk = np.zeros(k_n, dtype=np.float64)

                if cfg.mode == "R5":
                    # Global 1-to-1 MAP assignment via Hungarian on (K x (M + K)) + JPDA bipartite marginals
                    marg_match, marg_unk = _compute_jpda_bipartite_marginals(ll_mat, unk_ll)
                    cost = np.full((k_n, m_n + k_n), 1e9, dtype=np.float64)
                    cost[:, :m_n] = -ll_mat
                    for li in range(k_n):
                        cost[li, m_n + li] = -unk_ll[li]
                    row_ind, col_ind = linear_sum_assignment(cost)
                    for r_i, c_i in zip(row_ind, col_ind):
                        if c_i < m_n and marg_match[r_i, c_i] >= cfg.tau_accept:
                            chosen_dormant_col[r_i] = int(c_i)
                        else:
                            chosen_dormant_col[r_i] = None
                else:
                    # Independent per-tracklet scoring (R1, R2, R3, R4)
                    # Note: R1-R3 can optionally greedily claim a dormant ID sequentially, OR independent R4 can
                    # be evaluated to expose duplicate-assignment hazards! For R1-R3 we enforce simple greedy
                    # claiming; for R4 we evaluate independent posterior (tracking any duplicate collision!).
                    claimed_cols: set[int] = set()
                    for li, b_idx in enumerate(birth_indices):
                        # Softmax posterior over candidates + unknown for calibrated confidence reporting
                        scores = np.concatenate([[unk_ll[li]], ll_mat[li]])
                        mx = float(np.max(scores))
                        ex = np.exp(scores - mx)
                        probs = ex / float(np.sum(ex))
                        marg_unk[li] = float(probs[0])
                        marg_match[li, :] = probs[1:]

                        if cfg.mode == "R1":
                            # Greedy nearest Euclidean distance to B2 mean within kinematic gate
                            best_j = None
                            best_d = float("inf")
                            for lj, did in enumerate(dormant_ids):
                                if lj in claimed_cols:
                                    continue
                                dt_j = preds[did].evidence_age_s
                                gate = cfg.r1_base_gate_m + cfg.r1_speed_gate_m_s * dt_j
                                if dist_mat[li, lj] <= gate and dist_mat[li, lj] < best_d:
                                    best_d = float(dist_mat[li, lj])
                                    best_j = lj
                            if best_j is not None:
                                claimed_cols.add(best_j)
                                chosen_dormant_col[li] = best_j
                        elif cfg.mode == "R2":
                            # Greedy minimum Mahalanobis distance under B5_neg_ev within chi2 gate
                            best_j = None
                            best_m = float("inf")
                            for lj in range(m_n):
                                if lj in claimed_cols:
                                    continue
                                if (maha_mat[li, lj] ** 2) <= cfg.r2_maha_sq_gate and maha_mat[li, lj] < best_m:
                                    best_m = float(maha_mat[li, lj])
                                    best_j = lj
                            if best_j is not None:
                                claimed_cols.add(best_j)
                                chosen_dormant_col[li] = best_j
                        elif cfg.mode == "R3":
                            # Greedy maximum team+context log-likelihood above uniform background
                            best_j = None
                            best_ll = unk_ll[li] + cfg.r3_ll_margin_over_bg
                            for lj in range(m_n):
                                if lj in claimed_cols:
                                    continue
                                if ll_mat[li, lj] > best_ll:
                                    best_ll = float(ll_mat[li, lj])
                                    best_j = lj
                            if best_j is not None:
                                claimed_cols.add(best_j)
                                chosen_dormant_col[li] = best_j
                        elif cfg.mode == "R4":
                            # Independent probabilistic posterior with explicit I_unknown abstention
                            best_j = int(np.argmax(marg_match[li]))
                            if marg_match[li, best_j] >= cfg.tau_accept:
                                chosen_dormant_col[li] = best_j
                            else:
                                chosen_dormant_col[li] = None

                # Detect & resolve any duplicate dormant claim within same frame (possible in independent R4)
                used_this_frame: dict[int, int] = {}
                for li in range(k_n):
                    cj = chosen_dormant_col[li]
                    if cj is None:
                        continue
                    if cj in used_this_frame:
                        duplicate_assignments_same_frame += 1
                        prev_li = used_this_frame[cj]
                        # Keep higher-probability claimant, force lower claimant to abstain as unknown
                        if marg_match[li, cj] > marg_match[prev_li, cj]:
                            chosen_dormant_col[prev_li] = None
                            used_this_frame[cj] = li
                        else:
                            chosen_dormant_col[li] = None
                    else:
                        used_this_frame[cj] = li

                # Apply accepted associations and emit full decision records
                for li, b_idx in enumerate(birth_indices):
                    tid = tids[b_idx]
                    xy_k = pts[b_idx]
                    team_k = teams[b_idx]
                    app_k = apps[b_idx] if apps is not None else None
                    cj = chosen_dormant_col[li]

                    # Build top-5 candidate ranking from posterior probabilities
                    order_c = np.argsort(-marg_match[li])[:5]
                    top_cands: list[tuple[int, str, float]] = []
                    for col_idx in order_c:
                        p_val = float(marg_match[li, col_idx])
                        if p_val <= 1e-6:
                            continue
                        did = dormant_ids[int(col_idx)]
                        last_trk = mgr.identities[did].associated_tracklets[-1]
                        top_cands.append((did, last_trk, p_val))

                    best_col = int(np.argmax(marg_match[li]))
                    best_did = dormant_ids[best_col]
                    best_last_trk = mgr.identities[best_did].associated_tracklets[-1]
                    best_prob = float(marg_match[li, best_col])
                    best_dist = float(dist_mat[li, best_col])
                    best_maha = float(maha_mat[li, best_col])

                    if cj is not None:
                        did = dormant_ids[cj]
                        parent_trk = mgr.identities[did].associated_tracklets[-1]
                        p_ass = float(marg_match[li, cj])
                        prov = (
                            "reassociated_appearance_context"
                            if (cfg.use_appearance_cue and app_k is not None)
                            else "reassociated_spatial_context"
                        )
                        mgr.link_tracklet_to_identity(
                            identity_id=did,
                            tracklet_id=tid,
                            frame_id=fid,
                            timestamp_s=ts,
                            xy=xy_k,
                            obs_team=team_k,
                            appearance_vec=app_k,
                            confidence=p_ass,
                            provenance=prov,
                        )
                        active_ids_now.append(did)
                        decisions.append(
                            AssociationDecisionRecord(
                                tracklet_id=tid,
                                frame_index=t_idx,
                                frame_id=fid,
                                timestamp_s=ts,
                                obs_xy=(float(xy_k[0]), float(xy_k[1])),
                                obs_team=team_k,
                                n_dormant_candidates=m_n,
                                n_simultaneous_births=k_n,
                                decision="associated",
                                assigned_identity_id=did,
                                matched_dormant_identity_id=did,
                                matched_parent_tracklet_id=parent_trk,
                                assigned_prob=p_ass,
                                unknown_prob=float(marg_unk[li]),
                                top_candidates=top_cands,
                                best_candidate_identity_id=best_did,
                                best_candidate_parent_tracklet_id=best_last_trk,
                                best_candidate_prob=best_prob,
                                best_candidate_dist_m=best_dist,
                                best_candidate_maha=best_maha,
                            )
                        )
                    else:
                        hyp = mgr.create_identity(
                            tracklet_id=tid,
                            frame_id=fid,
                            timestamp_s=ts,
                            xy=xy_k,
                            obs_team=team_k,
                            appearance_vec=app_k,
                            confidence=float(marg_unk[li]),
                            provenance="abstained_unknown_birth",
                        )
                        active_ids_now.append(hyp.identity_id)
                        decisions.append(
                            AssociationDecisionRecord(
                                tracklet_id=tid,
                                frame_index=t_idx,
                                frame_id=fid,
                                timestamp_s=ts,
                                obs_xy=(float(xy_k[0]), float(xy_k[1])),
                                obs_team=team_k,
                                n_dormant_candidates=m_n,
                                n_simultaneous_births=k_n,
                                decision="abstained_unknown",
                                assigned_identity_id=hyp.identity_id,
                                matched_dormant_identity_id=None,
                                matched_parent_tracklet_id=None,
                                assigned_prob=float(marg_unk[li]),
                                unknown_prob=float(marg_unk[li]),
                                top_candidates=top_cands,
                                best_candidate_identity_id=best_did,
                                best_candidate_parent_tracklet_id=best_last_trk,
                                best_candidate_prob=best_prob,
                                best_candidate_dist_m=best_dist,
                                best_candidate_maha=best_maha,
                            )
                        )

        # 5. Update online co-observed pairwise team-shape stats strictly among active online identities
        mgr.update_coobserved_pair_stats(active_ids_now)

        # 6. Optional downstream full-pitch off-screen spatial evaluation (strided for speed)
        if collect_downstream_spatial and (t_idx % downstream_eval_stride == 0):
            eval_dormant = [
                iid
                for iid, h in mgr.identities.items()
                if h.status == "dormant" and 0.0 < (ts - h.last_obs_ts) <= downstream_max_age_s
            ]
            if eval_dormant:
                d_preds = mgr.predict_dormant_batch(
                    dormant_ids=eval_dormant,
                    timestamp_s=ts,
                    active_ids=active_ids_now,
                    est_camera=frame.est_camera,
                    use_b5=True,
                    use_neg_ev=(frame.est_camera is not None),
                    one_step_prop_var_m2=0.0,
                )
                for did, dp in d_preds.items():
                    h = mgr.identities[did]
                    downstream_spatial.append(
                        DownstreamSpatialRecord(
                            frame_index=t_idx,
                            frame_id=fid,
                            timestamp_s=ts,
                            identity_id=did,
                            anchor_tracklet_id=h.associated_tracklets[-1],
                            evidence_age_s=dp.evidence_age_s,
                            b2_mean_xy=dp.b2_mean_xy,
                            b2_cov_xy=dp.b2_cov_xy,
                            b5_mean_xy=dp.b5_mean_xy,
                            b5_cov_xy=dp.b5_cov_xy,
                            negev_mean_xy=dp.negev_mean_xy,
                            negev_cov_xy=dp.negev_cov_xy,
                            n_teammates_used=dp.n_teammates_used,
                            n_reassociations=h.n_reassociations,
                        )
                    )

        prev_est_cam = frame.est_camera

    id_to_trks = {iid: list(h.associated_tracklets) for iid, h in mgr.identities.items()}
    return PeriodAssociationOutput(
        method_id=cfg.method_id,
        decisions=decisions,
        tracklet_to_assigned_identity=dict(mgr.tracklet_to_identity),
        identity_to_tracklets=id_to_trks,
        duplicate_assignments_same_frame=duplicate_assignments_same_frame,
        downstream_spatial=downstream_spatial,
    )
