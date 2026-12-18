"""Week 5 probabilistic camera-aware negative-observation likelihood filter.

Mathematical Model:
Given a causal 2D Gaussian prior `p_t^-(x) = N(x; mu_t^-, Sigma_t^-)` (from B2, B5_all_history,
B5_ema_60s, or B5_corr_inflated) and the absence of a matched detection (`D_t = 0`) together with
a sanitized, uncertain camera estimate `est_cam_t`:

    L_t(x) = P(D_t = 0 | x) = 1 - strength * q_t(x) * p_det

    p_t^+(x | D_t = 0) = L_t(x) * p_t^-(x) / Z_t,    Z_t = E_{p_t^-}[L_t(x)]

Key Properties:
1. STRICTLY POSITIVE EVERYWHERE (`p_det < 1`): Never hard-clips probability to zero inside V_t,
   never deletes an unobserved player from the full-pitch state, and preserves support for
   in-FOV detector misses and unmodeled occlusions.
2. QUADRATURE-NORMALIZED UNBOUNDED-R^2 POSTERIOR LOG-LIKELIHOOD:
       NLL_post(y) = NLL_prior(y) - log L_t(y) + log Z_t_hat
   where `Z_t_hat` is computed via deterministic 2D Gauss-Hermite quadrature (`9 x 9 = 81` nodes).
   Directly comparable on R^2 against B2 and B5 Gaussian NLLs, and mathematically identical to the
   prior Gaussian NLL at `strength = 0.0` (exact no-negative-evidence control).
3. DETERMINISTIC 2D GAUSS-HERMITE QUADRATURE (`9 x 9 = 81` nodes spanning ±4.51 sigma):
   Zero Monte-Carlo jitter, exact prior Gaussian moments to 1e-15, and numerically approximated
   non-Gaussian posterior moments, Energy Score, and local-grid HDR (`25 x 25` adaptive grid).
4. NON-RECURSIVE CURRENT-FRAME BOUNDARY:
   Applies the current-frame likelihood `P(D_t = 0 | x_t)` to each causal prior `p_t^-(x_t)`
   independently rather than recursively multiplying consecutive non-detections across frames.
5. STRICT NON-ORACLE INVARIANT:
   Never reads `visibility_categories`, hidden ground truth, or simulator `ball_input`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from baselines.contract import PredictionRecord
from baselines.kinematic import _sym_psd
from visibility.camera import points_in_polygon
from visibility.camera_uncertainty import (
    EstimatedCameraObservation,
    camera_inclusion_probability_from_homography,
)


@dataclass(frozen=True)
class NegativeEvidenceConfig:
    """Configuration for probabilistic negative-observation likelihood update."""

    p_det: float = 0.85               # Parameterized conditional detection probability inside frame (< 1.0)
    strength: float = 1.0             # Negative-evidence strength eta in [0, 1]; 0.0 = exact prior identity
    hard_mask_mode: bool = False      # Diagnostic ONLY: hard exclusion inside estimated frustum (p_det=1, hard edge)
    quadrature_order: int = 9         # 1D Gauss-Hermite order (9 -> 81 deterministic 2D nodes)
    hdr_grid_n: int = 25              # Local adaptive 2D grid resolution for grid-approximated non-Gaussian HDR (25x25)
    min_likelihood_floor: float = 1e-6
    method_id: str = "B5_neg_ev"


_GH_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_2d_gauss_hermite_nodes(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(M, 2)` standard-normal 2D Gauss-Hermite nodes and `(M,)` weights summing to 1."""
    cached = _GH_CACHE.get(order)
    if cached is not None:
        return cached
    xs, ws = np.polynomial.hermite_e.hermegauss(int(order))
    ws = ws / math.sqrt(2.0 * math.pi)
    gx, gy = np.meshgrid(xs, xs)
    wx, wy = np.meshgrid(ws, ws)
    nodes = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    weights = (wx.ravel() * wy.ravel()).astype(np.float64)
    weights /= float(np.sum(weights))
    _GH_CACHE[order] = (nodes, weights)
    return nodes, weights


def _cholesky_2x2_batch(covs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized lower-triangular 2x2 Cholesky `(l00, l10, l11)` and `det` for `(N, 2, 2)` PSD matrices."""
    c00 = np.maximum(covs[:, 0, 0], 1e-6)
    c01 = 0.5 * (covs[:, 0, 1] + covs[:, 1, 0])
    c11 = np.maximum(covs[:, 1, 1], 1e-6)
    det = np.maximum(c00 * c11 - c01 * c01, 1e-10)
    l00 = np.sqrt(c00)
    l10 = c01 / l00
    l11 = np.sqrt(np.maximum(c11 - l10 * l10, 1e-10))
    return l00, l10, l11, det


def _gaussian_nll_batch(ys: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    c00 = np.maximum(covs[:, 0, 0], 1e-6)
    c01 = 0.5 * (covs[:, 0, 1] + covs[:, 1, 0])
    c11 = np.maximum(covs[:, 1, 1], 1e-6)
    det = np.maximum(c00 * c11 - c01 * c01, 1e-10)
    dx = ys[:, 0] - means[:, 0]
    dy = ys[:, 1] - means[:, 1]
    maha = (c11 * dx * dx - 2.0 * c01 * dx * dy + c00 * dy * dy) / det
    return math.log(2.0 * math.pi) + 0.5 * np.log(det) + 0.5 * maha


def negative_observation_likelihood(
    q_in_fov: np.ndarray,
    cfg: NegativeEvidenceConfig,
) -> np.ndarray:
    """Compute P(D_t = 0 | x) = max(floor, 1 - strength * q_t(x) * p_det)."""
    if cfg.hard_mask_mode:
        # Diagnostic hard mask: 1 outside estimated frustum, tiny floor inside
        return np.where(q_in_fov >= 0.5, float(cfg.min_likelihood_floor), 1.0)
    eff_pdet = float(np.clip(cfg.strength, 0.0, 1.0)) * float(np.clip(cfg.p_det, 0.0, 0.9999))
    return np.maximum(1.0 - eff_pdet * np.clip(q_in_fov, 0.0, 1.0), float(cfg.min_likelihood_floor))


def update_single_gaussian_with_negative_evidence(
    mean_prior: np.ndarray,
    cov_prior: np.ndarray,
    est_cam: EstimatedCameraObservation,
    cfg: NegativeEvidenceConfig,
    *,
    y_eval: np.ndarray | None = None,
    compute_hdr: bool = False,
) -> dict[str, object]:
    """Apply probabilistic negative evidence to one Gaussian prior (for unit tests, plots & animations)."""
    res = update_batch_gaussians_with_negative_evidence(
        means_prior=np.asarray(mean_prior, dtype=np.float64).reshape(1, 2),
        covs_prior=np.asarray(cov_prior, dtype=np.float64).reshape(1, 2, 2),
        H_est_batch=est_cam.est_homography_pitch_to_img.reshape(1, 3, 3),
        sigma_u=est_cam.boundary_sigma_u,
        sigma_v=est_cam.boundary_sigma_v,
        cfg=cfg,
        ys_eval=None if y_eval is None else np.asarray(y_eval, dtype=np.float64).reshape(1, 2),
        compute_hdr=compute_hdr,
        return_quadrature_nodes=True,
    )
    out = {
        "mean_xy": res["mean_post"][0],
        "cov_xy": res["cov_post"][0],
        "Z_t": float(res["Z_t"][0]),
        "nodes_xy": res["nodes_xy"][0],
        "node_weights": res["node_weights"][0],
        "prior_mass_in_est_fov": float(res["prior_mass_in_est_fov"][0]),
        "post_mass_in_est_fov": float(res["post_mass_in_est_fov"][0]),
    }
    if y_eval is not None:
        out["nll_exact_nats"] = float(res["nll_exact_nats"][0])
        out["energy_score_m"] = float(res["energy_score_m"][0])
        if compute_hdr:
            out["hdr_cov"] = {k: bool(v[0] > 0.5) for k, v in res["hdr_cov"].items()}
            out["hdr_area_m2"] = {k: float(v[0]) for k, v in res["hdr_area_m2"].items()}
    return out


def update_batch_gaussians_with_negative_evidence(
    *,
    means_prior: np.ndarray,
    covs_prior: np.ndarray,
    H_est_batch: np.ndarray,
    sigma_u: float,
    sigma_v: float,
    cfg: NegativeEvidenceConfig,
    ys_eval: np.ndarray | None = None,
    true_polygons: list[np.ndarray] | None = None,
    compute_hdr: bool = True,
    return_quadrature_nodes: bool = False,
) -> dict[str, object]:
    """Vectorized 2D Gauss-Hermite negative-evidence posterior update & scoring across N records.

    Guarantees:
    - When `cfg.strength == 0.0` and `not cfg.hard_mask_mode`, posterior mean/cov/NLL match the
      Gaussian prior to machine precision (`< 1e-12`).
    - All returned covariances are symmetric PSD (`eig >= 1e-6`).
    - When `ys_eval` is provided, computes quadrature-normalized unbounded-R^2 posterior NLL,
      weighted Energy Score on the deterministic Gauss-Hermite nodes, and numerically approximated
      non-Gaussian 50/80/90/95% HDR coverage & area on a local adaptive `hdr_grid_n x hdr_grid_n`
      grid spanning `[-3.6, +3.6]` prior standard deviations.
    """
    n = len(means_prior)
    if n == 0:
        return {
            "mean_post": np.empty((0, 2)),
            "cov_post": np.empty((0, 2, 2)),
            "Z_t": np.empty(0),
            "prior_mass_in_est_fov": np.empty(0),
            "post_mass_in_est_fov": np.empty(0),
        }

    z_nodes, w_prior = _get_2d_gauss_hermite_nodes(cfg.quadrature_order)
    m_nodes = len(z_nodes)
    l00, l10, l11, det_prior = _cholesky_2x2_batch(covs_prior)

    mean_post = np.empty((n, 2), dtype=np.float64)
    cov_post = np.empty((n, 2, 2), dtype=np.float64)
    Z_out = np.empty(n, dtype=np.float64)
    prior_est_fov = np.empty(n, dtype=np.float64)
    post_est_fov = np.empty(n, dtype=np.float64)
    post_true_fov = np.empty(n, dtype=np.float64) if true_polygons is not None else None
    es_out = np.empty(n, dtype=np.float64) if ys_eval is not None else None
    nll_out = np.empty(n, dtype=np.float64) if ys_eval is not None else None
    hdr_cov_out = {k: np.empty(n, dtype=np.float64) for k in ("50", "80", "90", "95")} if (ys_eval is not None and compute_hdr) else None
    hdr_area_out = {k: np.empty(n, dtype=np.float64) for k in ("50", "80", "90", "95")} if (ys_eval is not None and compute_hdr) else None
    nodes_saved = np.empty((n, m_nodes, 2), dtype=np.float64) if return_quadrature_nodes else None
    w_saved = np.empty((n, m_nodes), dtype=np.float64) if return_quadrature_nodes else None

    # Exact identity shortcut check for `strength == 0.0` (non-hard-mask)
    zero_ev = (not cfg.hard_mask_mode) and (cfg.strength <= 0.0 or cfg.p_det <= 0.0)

    # Precompute 1D adaptive HDR grid coordinates in standard-normal units [-3.6, 3.6]
    if ys_eval is not None and compute_hdr:
        g_n = int(cfg.hdr_grid_n)
        g_half = 3.6
        g_step = (2.0 * g_half) / g_n
        g_1d = np.linspace(-g_half + 0.5 * g_step, g_half - 0.5 * g_step, g_n, dtype=np.float64)
        gx_u, gy_u = np.meshgrid(g_1d, g_1d)
        grid_z = np.column_stack([gx_u.ravel(), gy_u.ravel()])  # (G, 2)
        grid_std_gauss = np.exp(-0.5 * np.sum(grid_z * grid_z, axis=1)) / (2.0 * math.pi)  # (G,)
        grid_cell_u2 = g_step * g_step

    chunk = 512
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        b = end - start
        mu_b = means_prior[start:end]          # (b, 2)
        l00_b = l00[start:end, None]           # (b, 1)
        l10_b = l10[start:end, None]
        l11_b = l11[start:end, None]
        H_b = H_est_batch[start:end]           # (b, 3, 3)

        # Map 81 standard-normal quadrature nodes to pitch space: (b, M, 2)
        px = mu_b[:, 0:1] + l00_b * z_nodes[None, :, 0]
        py = mu_b[:, 1:2] + l10_b * z_nodes[None, :, 0] + l11_b * z_nodes[None, :, 1]
        pts = np.stack([px, py], axis=-1)

        q_nodes = camera_inclusion_probability_from_homography(
            pts, H_b, sigma_u=sigma_u, sigma_v=sigma_v, hard_boundary=cfg.hard_mask_mode,
        )  # (b, M)
        like_nodes = np.ones_like(q_nodes) if zero_ev else negative_observation_likelihood(q_nodes, cfg)

        unnorm_w = w_prior[None, :] * like_nodes  # (b, M)
        Z_b = np.sum(unnorm_w, axis=1)            # (b,)
        safe_Z = np.maximum(Z_b, 1e-12)
        w_post = unnorm_w / safe_Z[:, None]       # (b, M)

        if zero_ev:
            mp = mu_b.copy()
            cp = covs_prior[start:end].copy()
        else:
            mp = np.sum(w_post[:, :, None] * pts, axis=1)  # (b, 2)
            diff = pts - mp[:, None, :]                     # (b, M, 2)
            c00_p = np.sum(w_post * diff[:, :, 0] * diff[:, :, 0], axis=1)
            c01_p = np.sum(w_post * diff[:, :, 0] * diff[:, :, 1], axis=1)
            c11_p = np.sum(w_post * diff[:, :, 1] * diff[:, :, 1], axis=1)
            cp = np.empty((b, 2, 2), dtype=np.float64)
            cp[:, 0, 0] = np.maximum(c00_p, 1e-6)
            cp[:, 0, 1] = c01_p
            cp[:, 1, 0] = c01_p
            cp[:, 1, 1] = np.maximum(c11_p, 1e-6)
            # Ensure every covariance is strictly PSD
            for bi in range(b):
                if cp[bi, 0, 0] * cp[bi, 1, 1] - cp[bi, 0, 1] ** 2 < 1e-8:
                    cp[bi] = _sym_psd(cp[bi], floor=1e-6)

        mean_post[start:end] = mp
        cov_post[start:end] = cp
        Z_out[start:end] = Z_b
        prior_est_fov[start:end] = np.sum(w_prior[None, :] * q_nodes, axis=1)
        post_est_fov[start:end] = np.sum(w_post * q_nodes, axis=1)

        if return_quadrature_nodes and nodes_saved is not None and w_saved is not None:
            nodes_saved[start:end] = pts
            w_saved[start:end] = w_post

        if true_polygons is not None and post_true_fov is not None:
            # Fast vectorized path when all true polygons are 4-vertex unclipped frustums
            polys_b = true_polygons[start:end]
            if all(len(p) == 4 for p in polys_b):
                pa = np.stack(polys_b, axis=0)  # (b, 4, 2)
                # Ensure CCW orientation vectorized via signed shoelace area
                sa = 0.5 * np.sum(pa[:, :, 0] * np.roll(pa[:, :, 1], -1, axis=1) - pa[:, :, 1] * np.roll(pa[:, :, 0], -1, axis=1), axis=1)
                pa = np.where(sa[:, None, None] >= 0.0, pa, pa[:, ::-1, :])
                edges = np.roll(pa, -1, axis=1) - pa  # (b, 4, 2)
                # pts: (b, M, 2) -> rel: (b, M, 4, 2)
                rel = pts[:, :, None, :] - pa[:, None, :, :]
                cross = edges[:, None, :, 0] * rel[:, :, :, 1] - edges[:, None, :, 1] * rel[:, :, :, 0]
                in_t = np.all(cross >= -1e-9, axis=2)  # (b, M)
                post_true_fov[start:end] = np.sum(w_post * in_t, axis=1)
            else:
                for bi in range(b):
                    in_t = points_in_polygon(pts[bi], polys_b[bi])
                    post_true_fov[start + bi] = float(np.sum(w_post[bi, in_t]))

        if ys_eval is not None and es_out is not None and nll_out is not None:
            y_b = ys_eval[start:end]  # (b, 2)
            # Exact weighted Energy Score on the 81 quadrature nodes:
            # ES(P, y) = sum_m w_m ||x_m - y|| - 0.5 * sum_{m,k} w_m w_k ||x_m - x_k||
            d_y = np.sqrt(np.sum((pts - y_b[:, None, :]) ** 2, axis=2))  # (b, M)
            term1 = np.sum(w_post * d_y, axis=1)
            pdx = pts[:, :, 0:1] - pts[:, None, :, 0]
            pdy = pts[:, :, 1:2] - pts[:, None, :, 1]
            pdist = np.sqrt(pdx * pdx + pdy * pdy)  # (b, M, M)
            # w_post[:, :, None] * w_post[:, None, :] * pdist summed over M, M
            term2 = np.einsum("bm,bmk,bk->b", w_post, pdist, w_post)
            es_out[start:end] = term1 - 0.5 * term2

            # Exact unbounded-R^2 posterior NLL: NLL_prior(y) - log L_t(y) + log Z_t
            nll_prior_b = _gaussian_nll_batch(y_b, mu_b, covs_prior[start:end])
            if zero_ev:
                nll_out[start:end] = nll_prior_b
            else:
                q_y = camera_inclusion_probability_from_homography(
                    y_b[:, None, :], H_b, sigma_u=sigma_u, sigma_v=sigma_v, hard_boundary=cfg.hard_mask_mode,
                )[:, 0]
                like_y = negative_observation_likelihood(q_y, cfg)
                nll_out[start:end] = nll_prior_b - np.log(like_y) + np.log(safe_Z)

            # Exact non-Gaussian 50/80/90/95% HDR membership & area on adaptive local grid
            if compute_hdr and hdr_cov_out is not None and hdr_area_out is not None:
                if zero_ev:
                    # Use exact analytical chi-square Gaussian HDR when strength == 0.0
                    c00 = np.maximum(covs_prior[start:end, 0, 0], 1e-6)
                    c01 = 0.5 * (covs_prior[start:end, 0, 1] + covs_prior[start:end, 1, 0])
                    c11 = np.maximum(covs_prior[start:end, 1, 1], 1e-6)
                    det_b = det_prior[start:end]
                    dx = y_b[:, 0] - mu_b[:, 0]
                    dy = y_b[:, 1] - mu_b[:, 1]
                    maha = (c11 * dx * dx - 2.0 * c01 * dx * dy + c00 * dy * dy) / det_b
                    sdet = np.sqrt(det_b)
                    for lvl, q_chi in (("50", 1.38629436), ("80", 3.21887582), ("90", 4.60517019), ("95", 5.99146455)):
                        hdr_cov_out[lvl][start:end] = (maha <= q_chi).astype(np.float64)
                        hdr_area_out[lvl][start:end] = math.pi * q_chi * sdet
                else:
                    # Transform local 25x25 grid via Cholesky L so Jacobian = sqrt(det_prior)
                    gpx = mu_b[:, 0:1] + l00_b * grid_z[None, :, 0]
                    gpy = mu_b[:, 1:2] + l10_b * grid_z[None, :, 0] + l11_b * grid_z[None, :, 1]
                    gpts = np.stack([gpx, gpy], axis=-1)  # (b, G, 2)
                    q_g = camera_inclusion_probability_from_homography(
                        gpts, H_b, sigma_u=sigma_u, sigma_v=sigma_v, hard_boundary=cfg.hard_mask_mode,
                    )
                    like_g = negative_observation_likelihood(q_g, cfg)
                    sdet = np.sqrt(det_prior[start:end])          # (b,)
                    cell_area_phys = grid_cell_u2 * sdet          # (b,)
                    # Physical posterior density p_post(x_g) = (std_gauss(z_g) / sdet) * like_g / Z_b
                    p_grid = (grid_std_gauss[None, :] / sdet[:, None]) * like_g / safe_Z[:, None]  # (b, G)
                    # Normalize tiny tail truncation (~0.03%) over the grid so cumulative mass reaches 1.0
                    g_mass = np.sum(p_grid, axis=1) * cell_area_phys
                    g_scale = np.where(g_mass > 1e-12, 1.0 / g_mass, 1.0)
                    p_grid_norm = p_grid * g_scale[:, None]
                    # Vectorized exact non-Gaussian HDR across the entire batch (zero Python loop!)
                    sp = np.sort(p_grid_norm, axis=1)[:, ::-1]                 # (b, G)
                    cmass = np.cumsum(sp, axis=1) * cell_area_phys[:, None]    # (b, G)
                    p_y_exact = np.exp(-nll_out[start:end]) * g_scale          # (b,)
                    row_idx = np.arange(b)
                    g_len = sp.shape[1]
                    for lvl, alpha in (("50", 0.50), ("80", 0.80), ("90", 0.90), ("95", 0.95)):
                        hits = cmass >= alpha
                        any_hit = np.any(hits, axis=1)
                        k_idx = np.where(any_hit, np.argmax(hits, axis=1), g_len - 1)
                        thresh = sp[row_idx, k_idx]
                        hdr_cov_out[lvl][start:end] = (p_y_exact >= thresh).astype(np.float64)
                        hdr_area_out[lvl][start:end] = (k_idx + 1).astype(np.float64) * cell_area_phys

    result: dict[str, object] = {
        "mean_post": mean_post,
        "cov_post": cov_post,
        "Z_t": Z_out,
        "prior_mass_in_est_fov": prior_est_fov,
        "post_mass_in_est_fov": post_est_fov,
    }
    if post_true_fov is not None:
        result["post_mass_in_true_fov"] = post_true_fov
    if es_out is not None and nll_out is not None:
        result["energy_score_m"] = es_out
        result["nll_exact_nats"] = nll_out
    if hdr_cov_out is not None and hdr_area_out is not None:
        result["hdr_cov"] = hdr_cov_out
        result["hdr_area_m2"] = hdr_area_out
    if return_quadrature_nodes and nodes_saved is not None and w_saved is not None:
        result["nodes_xy"] = nodes_saved
        result["node_weights"] = w_saved
    return result


def build_negative_evidence_prediction_records(
    prior_records: list[PredictionRecord],
    est_cam_lookup: dict[tuple[int, int], EstimatedCameraObservation],
    cfg: NegativeEvidenceConfig,
    *,
    n_resampled_particles: int = 64,
    seed: int = 202651,
) -> list[PredictionRecord]:
    """Wrap batch negative-evidence update into validated `PredictionRecord` objects (strictly non-oracle)."""
    non_abstained_idx = [idx for idx, r in enumerate(prior_records) if not r.abstained and r.mean_xy is not None and r.cov_xy is not None]
    out = list(prior_records)
    if not non_abstained_idx:
        return out

    means = np.vstack([prior_records[i].mean_xy for i in non_abstained_idx])
    covs = np.stack([prior_records[i].cov_xy for i in non_abstained_idx], axis=0)
    est_cams = [est_cam_lookup[(prior_records[i].period, prior_records[i].frame_id)] for i in non_abstained_idx]
    H_batch = np.stack([c.est_homography_pitch_to_img for c in est_cams], axis=0)
    su = float(est_cams[0].boundary_sigma_u)
    sv = float(est_cams[0].boundary_sigma_v)

    res = update_batch_gaussians_with_negative_evidence(
        means_prior=means,
        covs_prior=covs,
        H_est_batch=H_batch,
        sigma_u=su,
        sigma_v=sv,
        cfg=cfg,
        compute_hdr=False,
        return_quadrature_nodes=True,
    )

    rng = np.random.default_rng(seed)
    nodes_all = res["nodes_xy"]
    w_all = res["node_weights"]
    cfg_tag = f"neg_ev(pdet={cfg.p_det},str={cfg.strength},hard={int(cfg.hard_mask_mode)},cam={est_cams[0].preset_id})"

    for loc_k, orig_i in enumerate(non_abstained_idx):
        r = prior_records[orig_i]
        # Systematic resampling for PredictionRecord unweighted samples compatibility
        w = w_all[loc_k]
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        u0 = float(rng.random()) / float(n_resampled_particles)
        u = u0 + np.arange(n_resampled_particles, dtype=np.float64) / float(n_resampled_particles)
        idx_s = np.searchsorted(cdf, u)
        samples = nodes_all[loc_k][np.clip(idx_s, 0, len(w) - 1)]
        out[orig_i] = PredictionRecord(
            match_id=r.match_id,
            period=r.period,
            frame_id=r.frame_id,
            timestamp_s=r.timestamp_s,
            entity_id=r.entity_id,
            horizon_s=r.horizon_s,
            evidence_age_s=r.evidence_age_s,
            visibility_category=r.visibility_category,
            method_id=cfg.method_id,
            config_id=f"{r.config_id}+{cfg_tag}",
            abstained=False,
            mean_xy=res["mean_post"][loc_k],
            cov_xy=res["cov_post"][loc_k],
            samples_xy=samples,
            sample_weights=np.full(n_resampled_particles, 1.0 / n_resampled_particles, dtype=np.float64),
            provenance=r.provenance,
            uses_oracle_visibility_category=False,
            distribution_type="particles",
        )
    return out
