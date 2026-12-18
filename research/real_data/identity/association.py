"""Week 6 probabilistic re-entry association baselines (R0–R5) & causal online runner.

Baselines:
- R0_no_reentry: Never links re-entering tracklets; every new tracklet starts a new identity.
- R1_nearest_position: Greedy nearest Euclidean distance to B2 predicted position (kinematic gate).
- R2_mahalanobis_b5_negev: Greedy Mahalanobis distance under B5 + Week 5 negative-evidence predictive Gaussian.
- R3_team_context_aware: Greedy log-likelihood combining B5_neg_ev spatial density, kinematic plausibility,
  and noisy probabilistic team compatibility (no explicit unknown-posterior abstention).
- R4_probabilistic_unknown: Independent Bayesian posterior P(I_j | T_k, H_t) with explicit null
  hypothesis I_unknown and calibrated abstention threshold tau_accept.
- R5_global_bipartite: Global 1-to-1 assignment + exact/Williams-Lau BP bipartite marginal posterior
  over a consistent retained candidate graph with explicit I_unknown abstention.
- R5_global_bipartite_app (Level B ONLY): Adds causal real-image appearance log-likelihood when
  genuine broadcast image crops exist (strictly disabled on Level A).

STRICT NON-LEAKAGE:
Consumes ONLY `FragmentedPeriodStream`. Never reads persistent `entity_ids`, `FragmentationGroundTruth`,
future frames, exact camera polygons, or ground-truth visibility categories.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    one_step_prop_var_m2: float = 0.36      # Legacy Week 6 diagnostic only (used iff legacy_week6_t_cam_alignment=True)
    legacy_week6_t_cam_alignment: bool = False  # False = temporally aligned t_prev filter -> 1-step propagation
    use_kinematic_speed_penalty: bool = True    # Audit 4 ablation toggle (motion double-counting check)
    use_age_hazard_penalty: bool = True         # Audit 4 ablation toggle (heuristic age decay)
    jpda_prune_delta_nats: float = 14.0         # Edge pruning threshold for multi-tracklet components
    jpda_max_edges_per_row: int = 10            # Max edges/row in multi-tracklet components (K=1 uses ALL M edges!)
    jpda_exact_max_k: int = 6                   # Exact joint 1-to-1 enumeration up to Kc <= 6; Williams-Lau BP for Kc > 6
    jpda_bp_iters: int = 60                     # Williams-Lau (2014) bipartite partial-matching BP iterations
    legacy_unpruned_hungarian: bool = False     # False = consistent acceptable-edge global 1-to-1 assignment over active_mask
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
    top_candidates: list[tuple[int, str, float]]  # Up to top-5 [(identity_id, last_tracklet_id, prob)] for compact logs
    all_candidate_probs: list[tuple[int, str, float]]  # COMPLETE marginal distribution over all retained edges (no top-5 truncation)
    pruned_mass: float                      # Independent-row softmax pruning-mass diagnostic (NOT exact joint posterior pruned mass; 0.0 for K=1)
    best_candidate_identity_id: int | None
    best_candidate_parent_tracklet_id: str | None
    best_candidate_prob: float
    best_candidate_dist_m: float | None
    best_candidate_maha: float | None
    pruned_candidate_last_tracklets: list[str] = field(default_factory=list)  # Anonymous last tracklets of dormant IDs removed by edge pruning (eval-only GT audit)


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
    jpda_diagnostics: dict[str, Any] = None  # Populated with Audit 3 marginal/pruning/constraint stats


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
    """Compute unnormalized heuristic log-linear association score l_{k,j}, Euclidean dist, and Mahalanobis dist.

    NOTE (Week 6.1 Audit 4): Combining Gaussian spatial density with the kinematic speed penalty,
    cosine appearance log-odds, and linear age decay yields a heuristic log-linear association score
    (empirically calibrated via LOMO) rather than a strictly factorized generative joint likelihood.
    """
    mu, cov = _select_pred_mean_cov(pred, cfg.spatial_prior)
    dist_m = float(np.linalg.norm(obs_xy - mu))
    ll_spatial, maha_sq = _gaussian_logpdf_2d(obs_xy, mu, cov, cfg.min_spatial_var_m2)
    maha = math.sqrt(maha_sq)

    # Kinematic speed plausibility from last observed position (optional Audit 4 toggle)
    dt_s = max(pred.evidence_age_s, 0.2)
    ll_kin = 0.0
    if cfg.use_kinematic_speed_penalty:
        disp_last = float(np.linalg.norm(obs_xy - hyp.last_obs_xy))
        v_req = disp_last / dt_s
        if dt_s >= 0.8 and v_req > cfg.hard_speed_limit_m_s:
            ll_kin = -40.0
        elif v_req > cfg.soft_speed_limit_m_s:
            excess = (v_req - cfg.soft_speed_limit_m_s) / 1.5
            ll_kin = -0.5 * excess * excess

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

    # Mild temporal hazard decay (optional Audit 4 toggle)
    ll_age = (-0.015 * min(dt_s, 60.0)) if cfg.use_age_hazard_penalty else 0.0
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


def _logsumexp_arr(vals: np.ndarray) -> float:
    m = float(np.max(vals))
    if not math.isfinite(m):
        return -float("inf")
    return m + math.log(float(np.sum(np.exp(vals - m))))


def _williams_lau_bp_marginals(
    ll_sub: np.ndarray,
    unk_sub: np.ndarray,
    *,
    n_iters: int = 60,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Williams & Lau (2014) log-domain belief propagation for bipartite partial 1-to-1 matchings.

    Guarantees at convergence:
    - Every tracklet row sums to 1.0 (`sum_j P[k,j] + P_unk[k] == 1.0` to `< 1e-12`).
    - Every dormant column sums to `<= 1.0` (`sum_k P[k,j] < 1.0` to `< 1e-9`).
    - Exact on trees and K=1 components; tight Bethe-permanent approximation on loopy graphs.
    """
    kc, mc = ll_sub.shape
    if kc == 0:
        return np.zeros((0, mc), dtype=np.float64), np.zeros(0, dtype=np.float64)
    if mc == 0:
        return np.zeros((kc, 0), dtype=np.float64), np.ones(kc, dtype=np.float64)

    # Log odds relative to tracklet k being I_unknown: log_A[k, j] = ll_sub[k, j] - unk_sub[k]
    log_a = ll_sub - unk_sub[:, None]
    valid = np.isfinite(log_a) & (log_a > -1e5)

    # Messages: log_nu[j, k] <= 0 (dormant j -> tracklet k), initialized to 0.0 (nu = 1.0)
    log_nu = np.zeros((mc, kc), dtype=np.float64)
    log_mu = np.full((kc, mc), -float("inf"), dtype=np.float64)

    for _ in range(n_iters):
        # Tracklet -> dormant messages: log_mu[k, j] = log_a[k, j] - log(1 + sum_{j'!=j} exp(log_a[k,j'] + log_nu[j',k]))
        for k in range(kc):
            v_cols = np.flatnonzero(valid[k])
            if len(v_cols) == 0:
                continue
            terms = log_a[k, v_cols] + log_nu[v_cols, k]
            # Total log-denom including 0.0 (= log 1.0 for I_unknown)
            for idx_local, j in enumerate(v_cols):
                if len(v_cols) == 1:
                    denom = 0.0
                else:
                    others = np.delete(terms, idx_local)
                    denom = _logsumexp_arr(np.concatenate(([0.0], others)))
                log_mu[k, j] = float(log_a[k, j] - denom)

        # Dormant -> tracklet messages: log_nu_new[j, k] = -log(1 + sum_{k'!=k} exp(log_mu[k', j]))
        max_delta = 0.0
        for j in range(mc):
            v_rows = np.flatnonzero(valid[:, j])
            if len(v_rows) <= 1:
                continue
            m_terms = log_mu[v_rows, j]
            for idx_local, k in enumerate(v_rows):
                others = np.delete(m_terms, idx_local)
                new_val = -_logsumexp_arr(np.concatenate(([0.0], others)))
                # Mild damping (0.7) ensures rapid monotone convergence even on dense symmetric loops
                blended = 0.7 * new_val + 0.3 * log_nu[j, k]
                d = abs(blended - log_nu[j, k])
                if d > max_delta:
                    max_delta = d
                log_nu[j, k] = blended
        if max_delta < tol:
            break

    # Final marginals from converged messages
    marg_match = np.zeros((kc, mc), dtype=np.float64)
    marg_unk = np.zeros(kc, dtype=np.float64)
    for k in range(kc):
        v_cols = np.flatnonzero(valid[k])
        if len(v_cols) == 0:
            marg_unk[k] = 1.0
            continue
        scores = np.concatenate(([0.0], log_a[k, v_cols] + log_nu[v_cols, k]))
        mx = float(np.max(scores))
        ex = np.exp(scores - mx)
        z = float(np.sum(ex))
        marg_unk[k] = float(ex[0] / z)
        marg_match[k, v_cols] = ex[1:] / z

    return marg_match, marg_unk


def _compute_jpda_bipartite_marginals(
    ll_matrix: np.ndarray,
    unk_ll: np.ndarray,
    *,
    prune_delta_nats: float = 14.0,
    max_edges_per_row: int = 10,
    exact_max_k: int = 6,
    bp_iters: int = 60,
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute bipartite 1-to-1 marginal probabilities: exact for K=1 (all M edges) & Kc<=exact_max_k,
    Williams-Lau (2014) log-domain belief propagation for Kc > exact_max_k.

    Guarantees:
    - Every row sums to 1.0 (`sum_j P[k,j] + P_unk[k] == 1.0`).
    - Every dormant column sums to `<= 1.0` (`sum_k P[k,j] <= 1.0`).
    - Note: Multi-tracklet components with pruned edges or BP (`Kc > exact_max_k`) are approximate
      and explicitly counted in `diagnostics` (never mislabeled as globally exact).
    """
    k_n, m_n = ll_matrix.shape
    marg_match = np.zeros((k_n, m_n), dtype=np.float64)
    marg_unk = np.zeros(k_n, dtype=np.float64)
    active_mask = np.zeros((k_n, m_n), dtype=bool)
    pruned_mass_per_row = np.zeros(k_n, dtype=np.float64)
    diag: dict[str, Any] = {
        "n_rows": int(k_n),
        "n_rows_gt5_viable": 0,
        "active_mask": active_mask,
        "n_pruned_edges_total": 0,
        # Explicitly qualified: independent-row softmax pruning-mass diagnostic (NOT exact joint posterior pruned mass)
        "independent_row_pruned_mass_per_row": pruned_mass_per_row,
        "independent_row_pruned_mass_total": 0.0,
        "pruned_mass_per_row": pruned_mass_per_row,
        "pruned_mass_total": 0.0,
        "component_sizes": [],
        "n_single_exact": 0,
        "n_multi_exact": 0,
        "n_bp_approx": 0,
        "max_row_sum_err": 0.0,
        "max_col_cap_violation": 0.0,
    }

    if k_n == 0:
        return (marg_match, marg_unk, diag) if return_diagnostics else (marg_match, marg_unk)
    if m_n == 0:
        marg_unk[:] = 1.0
        return (marg_match, marg_unk, diag) if return_diagnostics else (marg_match, marg_unk)

    # Identify viable edges per row and measure how many rows have > 5 viable candidates
    row_max = np.maximum(np.max(ll_matrix, axis=1), unk_ll)
    active_edges: list[list[int]] = []
    for k in range(k_n):
        viable = [j for j in range(m_n) if ll_matrix[k, j] >= row_max[k] - prune_delta_nats]
        if len(viable) > 5:
            diag["n_rows_gt5_viable"] += 1
        if k_n == 1:
            # Single tracklet: keep ALL M candidates (zero candidate-edge pruning!)
            kept = list(range(m_n))
            active_edges.append(kept)
            active_mask[k, :] = True
        else:
            if len(viable) > max_edges_per_row:
                viable.sort(key=lambda j: -float(ll_matrix[k, j]))
                kept = viable[:max_edges_per_row]
            else:
                kept = viable
            active_edges.append(kept)
            if kept:
                active_mask[k, kept] = True

            # Independent-row softmax pruning-mass diagnostic (NOT exact joint posterior pruned mass)
            kept_set = set(kept)
            full_scores = np.concatenate(([float(unk_ll[k])], ll_matrix[k]))
            mx = float(np.max(full_scores))
            ex = np.exp(full_scores - mx)
            z_full = float(np.sum(ex))
            dropped_ex = sum(float(ex[j + 1]) for j in range(m_n) if j not in kept_set)
            pruned_mass_per_row[k] = dropped_ex / max(z_full, 1e-12)

    diag["n_pruned_edges_total"] = int(k_n * m_n - int(np.sum(active_mask)))
    diag["pruned_mass_total"] = float(np.sum(pruned_mass_per_row))
    diag["independent_row_pruned_mass_total"] = diag["pruned_mass_total"]

    # Connected components over tracklets sharing any active dormant candidate in `active_mask`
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

        diag["component_sizes"].append(len(comp_k))

        if len(comp_k) == 1:
            # Isolated single tracklet over its retained active_edges[k] (all M edges when k_n==1).
            # Restricting to active_edges[k] guarantees strict candidate-graph consistency and zero
            # cross-component column-capacity bleed when k_n >= 2.
            k = comp_k[0]
            kept_k = active_edges[k]
            if not kept_k:
                marg_unk[k] = 1.0
            else:
                kept_arr = np.asarray(kept_k, dtype=np.int64)
                scores = np.concatenate(([float(unk_ll[k])], ll_matrix[k, kept_arr]))
                mx = float(np.max(scores))
                ex = np.exp(scores - mx)
                z = float(np.sum(ex))
                marg_unk[k] = float(ex[0] / z)
                marg_match[k, kept_arr] = ex[1:] / z
            diag["n_single_exact"] += 1
        elif len(comp_k) <= exact_max_k:
            # Exact enumeration of valid 1-to-1 joint matchings within connected component (over active_edges)
            comp_k.sort()
            kc = len(comp_k)
            row_shifts = [float(row_max[k]) for k in comp_k]
            opts_per_row: list[list[tuple[int, float]]] = []
            for local_i, k in enumerate(comp_k):
                sh = row_shifts[local_i]
                row_opts = [(-1, float(unk_ll[k]) - sh)]
                for j in active_edges[k]:
                    row_opts.append((j, float(ll_matrix[k, j]) - sh))
                opts_per_row.append(row_opts)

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
            diag["n_multi_exact"] += 1
        else:
            # Williams & Lau (2014) log-domain bipartite BP: guarantees row sum == 1.0 AND col sum <= 1.0!
            comp_k.sort()
            comp_j = sorted({j for k in comp_k for j in active_edges[k]})
            kc = len(comp_k)
            mc = len(comp_j)
            j_to_col = {j: idx for idx, j in enumerate(comp_j)}
            ll_sub = np.full((kc, mc), -float("inf"), dtype=np.float64)
            unk_sub = np.array([float(unk_ll[k]) for k in comp_k], dtype=np.float64)
            for li, k in enumerate(comp_k):
                for j in active_edges[k]:
                    ll_sub[li, j_to_col[j]] = float(ll_matrix[k, j])
            sub_m, sub_u = _williams_lau_bp_marginals(ll_sub, unk_sub, n_iters=bp_iters)
            for li, k in enumerate(comp_k):
                marg_unk[k] = float(sub_u[li])
                for j in comp_j:
                    marg_match[k, j] = float(sub_m[li, j_to_col[j]])
            diag["n_bp_approx"] += 1

    # Total independent-row softmax pruning-mass diagnostic across all rows
    diag["pruned_mass_total"] = float(np.sum(pruned_mass_per_row))
    diag["independent_row_pruned_mass_total"] = diag["pruned_mass_total"]
    row_sums = np.sum(marg_match, axis=1) + marg_unk
    col_sums = np.sum(marg_match, axis=0)
    diag["max_row_sum_err"] = float(np.max(np.abs(row_sums - 1.0)))
    diag["max_col_cap_violation"] = float(np.max(np.maximum(0.0, col_sums - 1.0)))

    return (marg_match, marg_unk, diag) if return_diagnostics else (marg_match, marg_unk)


def _solve_r5_global_assignment(
    ll_mat: np.ndarray,
    unk_ll: np.ndarray,
    marg_match: np.ndarray,
    marg_unk: np.ndarray,
    active_mask: np.ndarray,
    tau_accept: float,
    *,
    legacy_unpruned_hungarian: bool = False,
) -> tuple[list[int | None], dict[str, int]]:
    """Solve global 1-to-1 R5 assignment over the retained candidate graph with explicit I_unknown abstention.

    Default (`legacy_unpruned_hungarian=False`):
      - Restricts candidate edges strictly to:
        `accept_mask = active_mask & (marg_match >= tau_accept) & (marg_match >= marg_unk[:, None])`
      - Solves global 1-to-1 Hungarian maximizing `sum_{(k,j) in M} (marg_match[k,j] - tau_accept)` vs `0`
        for abstaining to `I_unknown`.
      - Guarantees every accepted edge lies in `active_mask`, satisfies `marg_match >= tau_accept`,
        beats `I_unknown` (`marg_match >= marg_unk`), satisfies global 1-to-1 matching, and cannot be
        blocked by a pruned or below-threshold edge.

    Also computes legacy unpruned-`ll_mat` Hungarian diagnostics (`assign_diag`) for exact before/after auditing.
    """
    k_n, m_n = ll_mat.shape
    assign_diag: dict[str, int] = {
        "n_legacy_hungarian_selected_dormant": 0,
        "n_legacy_hungarian_selected_pruned_edge": 0,
        "n_legacy_hungarian_rejected_zero_marginal": 0,
        "n_legacy_hungarian_rejected_below_tau": 0,
        "n_legacy_hungarian_rejected_pos_below_tau": 0,
        "n_subthreshold_blocking_events": 0,
        "n_subthreshold_blocking_rows": 0,
        "n_subthreshold_blocking_reassigned_rows": 0,
        "n_legacy_accepted_total": 0,
        "n_consistent_accepted_total": 0,
        "n_consistent_pruned_violations": 0,
        "n_consistent_threshold_violations": 0,
    }
    if k_n == 0 or m_n == 0:
        return [None] * k_n, assign_diag

    # 1. Legacy unpruned Hungarian diagnostic (for exact before/after audit instrumentation)
    legacy_cost = np.full((k_n, m_n + k_n), 1e9, dtype=np.float64)
    legacy_cost[:, :m_n] = -ll_mat
    for li in range(k_n):
        legacy_cost[li, m_n + li] = -unk_ll[li]
    leg_r, leg_c = linear_sum_assignment(legacy_cost)
    legacy_accepted: dict[int, int] = {}
    for r_i, c_i in zip(leg_r, leg_c):
        r_i = int(r_i)
        c_i = int(c_i)
        if c_i < m_n:
            assign_diag["n_legacy_hungarian_selected_dormant"] += 1
            if not bool(active_mask[r_i, c_i]):
                assign_diag["n_legacy_hungarian_selected_pruned_edge"] += 1
            p_rc = float(marg_match[r_i, c_i])
            if p_rc >= tau_accept:
                legacy_accepted[r_i] = c_i
            else:
                assign_diag["n_legacy_hungarian_rejected_below_tau"] += 1
                if p_rc <= 0.0:
                    assign_diag["n_legacy_hungarian_rejected_zero_marginal"] += 1
                else:
                    assign_diag["n_legacy_hungarian_rejected_pos_below_tau"] += 1

    # 2. Consistent acceptable-edge global 1-to-1 Hungarian over `active_mask & (marg_match >= max(tau_accept, marg_unk))`
    accept_mask = active_mask & (marg_match >= tau_accept) & (marg_match >= marg_unk[:, None])
    cons_cost = np.full((k_n, m_n + k_n), 1e9, dtype=np.float64)
    for li in range(k_n):
        cons_cost[li, m_n + li] = 0.0
        for lj in np.flatnonzero(accept_mask[li]):
            cons_cost[li, int(lj)] = -(float(marg_match[li, int(lj)]) - tau_accept) - 1e-12
    cons_r, cons_c = linear_sum_assignment(cons_cost)
    cons_accepted: dict[int, int] = {}
    for r_i, c_i in zip(cons_r, cons_c):
        r_i = int(r_i)
        c_i = int(c_i)
        if c_i < m_n and bool(accept_mask[r_i, c_i]):
            cons_accepted[r_i] = c_i
            if not bool(active_mask[r_i, c_i]):
                assign_diag["n_consistent_pruned_violations"] += 1
            if float(marg_match[r_i, c_i]) < tau_accept:
                assign_diag["n_consistent_threshold_violations"] += 1

    assign_diag["n_legacy_accepted_total"] = len(legacy_accepted)
    assign_diag["n_consistent_accepted_total"] = len(cons_accepted)
    if cons_accepted != legacy_accepted:
        assign_diag["n_subthreshold_blocking_events"] = 1
        for r_i, c_new in cons_accepted.items():
            if r_i not in legacy_accepted:
                assign_diag["n_subthreshold_blocking_rows"] += 1
            elif legacy_accepted[r_i] != c_new:
                assign_diag["n_subthreshold_blocking_reassigned_rows"] += 1

    active_accepted = legacy_accepted if legacy_unpruned_hungarian else cons_accepted
    return [active_accepted.get(r_i, None) for r_i in range(k_n)], assign_diag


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
    prev_timestamp_s: float | None = None
    prev_active_ids: list[int] = []
    prev_active_xy: dict[int, np.ndarray] = {}

    jpda_agg: dict[str, Any] = {
        "n_events_total": 0,
        "n_rows_total": 0,
        "n_rows_gt5_viable": 0,
        "n_pruned_edges_total": 0,
        "pruned_mass_sum": 0.0,
        "max_pruned_mass_row": 0.0,
        "independent_row_pruned_mass_sum": 0.0,
        "max_independent_row_pruned_mass_row": 0.0,
        "component_size_hist": {},
        "n_single_exact": 0,
        "n_multi_exact": 0,
        "n_bp_approx": 0,
        "max_row_sum_err": 0.0,
        "max_col_cap_violation": 0.0,
        # Week 6.1.1 candidate-graph & assignment consistency instrumentation
        "n_legacy_hungarian_selected_dormant": 0,
        "n_legacy_hungarian_selected_pruned_edge": 0,
        "n_legacy_hungarian_rejected_zero_marginal": 0,
        "n_legacy_hungarian_rejected_below_tau": 0,
        "n_legacy_hungarian_rejected_pos_below_tau": 0,
        "n_subthreshold_blocking_events": 0,
        "n_subthreshold_blocking_rows": 0,
        "n_subthreshold_blocking_reassigned_rows": 0,
        "n_legacy_accepted_total": 0,
        "n_consistent_accepted_total": 0,
        "n_consistent_pruned_violations": 0,
        "n_consistent_threshold_violations": 0,
    }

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
                            all_candidate_probs=[],
                            pruned_mass=0.0,
                            best_candidate_identity_id=None,
                            best_candidate_parent_tracklet_id=None,
                            best_candidate_prob=0.0,
                            best_candidate_dist_m=None,
                            best_candidate_maha=None,
                        )
                    )
            else:
                # Predict dormant distributions causally:
                # Default (Week 6.1): exact temporal alignment t_prev -> filter with prev_est_cam -> 1-step propagation to t.
                # Optional legacy diagnostic (`legacy_week6_t_cam_alignment=True`): reproduces original Week 6 behavior.
                if cfg.legacy_week6_t_cam_alignment:
                    preds = mgr.predict_dormant_batch(
                        dormant_ids=dormant_ids,
                        timestamp_s=ts,
                        active_ids=active_ids_now,
                        est_camera=prev_est_cam if cfg.spatial_prior == "b5_negev" else None,
                        use_b5=(cfg.spatial_prior in ("b5", "b5_negev")),
                        use_neg_ev=(cfg.spatial_prior == "b5_negev"),
                        one_step_prop_var_m2=cfg.one_step_prop_var_m2,
                    )
                else:
                    preds = mgr.predict_dormant_for_reentry(
                        dormant_ids=dormant_ids,
                        reentry_timestamp_s=ts,
                        active_ids_now=active_ids_now,
                        prev_timestamp_s=prev_timestamp_s,
                        prev_active_ids=prev_active_ids,
                        prev_active_xy=prev_active_xy,
                        prev_est_camera=prev_est_cam if cfg.spatial_prior == "b5_negev" else None,
                        use_b5=(cfg.spatial_prior in ("b5", "b5_negev")),
                        use_neg_ev=(cfg.spatial_prior == "b5_negev"),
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
                pruned_mass_rows = np.zeros(k_n, dtype=np.float64)
                active_mask = np.ones((k_n, m_n), dtype=bool)

                if cfg.mode == "R5":
                    # Bipartite marginals over retained candidate graph `active_mask`
                    marg_match, marg_unk, jdiag = _compute_jpda_bipartite_marginals(
                        ll_mat,
                        unk_ll,
                        prune_delta_nats=cfg.jpda_prune_delta_nats,
                        max_edges_per_row=cfg.jpda_max_edges_per_row,
                        exact_max_k=cfg.jpda_exact_max_k,
                        bp_iters=cfg.jpda_bp_iters,
                        return_diagnostics=True,
                    )
                    active_mask = jdiag["active_mask"]
                    pruned_mass_rows = jdiag["independent_row_pruned_mass_per_row"]
                    jpda_agg["n_events_total"] += 1
                    jpda_agg["n_rows_total"] += jdiag["n_rows"]
                    jpda_agg["n_rows_gt5_viable"] += jdiag["n_rows_gt5_viable"]
                    jpda_agg["n_pruned_edges_total"] += jdiag["n_pruned_edges_total"]
                    jpda_agg["pruned_mass_sum"] += jdiag["independent_row_pruned_mass_total"]
                    jpda_agg["independent_row_pruned_mass_sum"] += jdiag["independent_row_pruned_mass_total"]
                    if len(pruned_mass_rows) > 0:
                        rmax = float(np.max(pruned_mass_rows))
                        jpda_agg["max_pruned_mass_row"] = max(jpda_agg["max_pruned_mass_row"], rmax)
                        jpda_agg["max_independent_row_pruned_mass_row"] = max(
                            jpda_agg["max_independent_row_pruned_mass_row"], rmax
                        )
                    for cs in jdiag["component_sizes"]:
                        ck = str(int(cs))
                        jpda_agg["component_size_hist"][ck] = jpda_agg["component_size_hist"].get(ck, 0) + 1
                    jpda_agg["n_single_exact"] += jdiag["n_single_exact"]
                    jpda_agg["n_multi_exact"] += jdiag["n_multi_exact"]
                    jpda_agg["n_bp_approx"] += jdiag["n_bp_approx"]
                    jpda_agg["max_row_sum_err"] = max(jpda_agg["max_row_sum_err"], jdiag["max_row_sum_err"])
                    jpda_agg["max_col_cap_violation"] = max(jpda_agg["max_col_cap_violation"], jdiag["max_col_cap_violation"])

                    chosen_dormant_col, assign_diag = _solve_r5_global_assignment(
                        ll_mat,
                        unk_ll,
                        marg_match,
                        marg_unk,
                        active_mask,
                        cfg.tau_accept,
                        legacy_unpruned_hungarian=cfg.legacy_unpruned_hungarian,
                    )
                    for dk, dv in assign_diag.items():
                        jpda_agg[dk] += dv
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

                    # Build COMPLETE sorted candidate probability distribution over retained edges (zero top-5 truncation!)
                    order_all = np.argsort(-marg_match[li])
                    all_cands: list[tuple[int, str, float]] = []
                    for col_idx in order_all:
                        p_val = float(marg_match[li, col_idx])
                        if p_val <= 0.0:
                            continue
                        did = dormant_ids[int(col_idx)]
                        last_trk = mgr.identities[did].associated_tracklets[-1]
                        all_cands.append((did, last_trk, p_val))
                    top_cands = [c for c in all_cands[:5] if c[2] > 1e-6]
                    pmass = float(pruned_mass_rows[li])
                    pruned_last_trks = [
                        mgr.identities[dormant_ids[j]].associated_tracklets[-1]
                        for j in range(m_n)
                        if not bool(active_mask[li, j])
                    ]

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
                                all_candidate_probs=all_cands,
                                pruned_mass=pmass,
                                best_candidate_identity_id=best_did,
                                best_candidate_parent_tracklet_id=best_last_trk,
                                best_candidate_prob=best_prob,
                                best_candidate_dist_m=best_dist,
                                best_candidate_maha=best_maha,
                                pruned_candidate_last_tracklets=pruned_last_trks,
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
                                all_candidate_probs=all_cands,
                                pruned_mass=pmass,
                                best_candidate_identity_id=best_did,
                                best_candidate_parent_tracklet_id=best_last_trk,
                                best_candidate_prob=best_prob,
                                best_candidate_dist_m=best_dist,
                                best_candidate_maha=best_maha,
                                pruned_candidate_last_tracklets=pruned_last_trks,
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
        prev_timestamp_s = ts
        prev_active_ids = list(active_ids_now)
        prev_active_xy = {aid: mgr.identities[aid].last_obs_xy.copy() for aid in active_ids_now}

    id_to_trks = {iid: list(h.associated_tracklets) for iid, h in mgr.identities.items()}
    return PeriodAssociationOutput(
        method_id=cfg.method_id,
        decisions=decisions,
        tracklet_to_assigned_identity=dict(mgr.tracklet_to_identity),
        identity_to_tracklets=id_to_trks,
        duplicate_assignments_same_frame=duplicate_assignments_same_frame,
        downstream_spatial=downstream_spatial,
        jpda_diagnostics=jpda_agg,
    )
