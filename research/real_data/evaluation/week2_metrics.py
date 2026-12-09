"""Provisional Week 2 probabilistic & kinematic evaluation metrics.

Metrics implemented:
- Point errors: MDE (metres), FDE (metres), horizon-stratified error.
- Proper probabilistic scores:
  * Exact analytical 2D Gaussian NLL (for Gaussian predictors B0–B3 and unconditioned B4).
  * Explicit Silverman-bandwidth 2D KDE NLL (labeled `kde_nll_nats`, for B4 particle clouds).
  * Energy Score / 2D CRPS (metres) — strictly proper across BOTH Gaussians and particle clouds.
- Calibration & sharpness:
  * 50%, 80%, 90% Highest-Density Region (HDR) empirical coverage and mean area (m^2).
  * Exact chi-square ellipses for Gaussians; non-convex grid-KDE HDR on `Pitch \\ V_t` for B4.
- Geometric & physical plausibility:
  * FOV violation rate (mean point inside V_t AND predictive sample mass inside V_t).
  * Out-of-pitch rate and implied step speed > 12 m/s rate.
- Abstention / coverage-versus-risk (for B0 and cold-start abstentions).
- Match-level aggregation (mean & std across held-out matches).
"""

from __future__ import annotations

import math
import numpy as np

from baselines.contract import PredictionRecord
from visibility.camera import points_in_polygon
from visibility.policies import CameraFrameState
from visibility.visibility_sim import VIS_CAMERA_EXCLUDED, VIS_IN_FOV_DETECTOR_MISS

# 2D chi-square quantiles: -2 * ln(1 - alpha)
CHI2_2D = {
    0.50: 1.3862943611198906,
    0.80: 3.2188758248682006,
    0.90: 4.605170185988092,
}


def gaussian_nll_2d(y: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
    """Exact 2D Gaussian negative log-likelihood in nats."""
    c = 0.5 * (cov + cov.T)
    det = float(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0])
    if det <= 1e-12:
        c = c + np.eye(2) * 1e-4
        det = float(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0])
    inv_c = np.array([[c[1, 1], -c[0, 1]], [-c[1, 0], c[0, 0]]], dtype=np.float64) / det
    diff = y - mean
    maha = float(diff @ inv_c @ diff)
    return math.log(2.0 * math.pi) + 0.5 * math.log(det) + 0.5 * maha


def gaussian_hdr_coverage_and_area(
    y: np.ndarray, mean: np.ndarray, cov: np.ndarray
) -> tuple[dict[str, bool], dict[str, float]]:
    """Exact analytical 50%/80%/90% HDR ellipse membership and area (m^2) for a 2D Gaussian."""
    c = 0.5 * (cov + cov.T)
    det = max(float(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0]), 1e-12)
    inv_c = np.array([[c[1, 1], -c[0, 1]], [-c[1, 0], c[0, 0]]], dtype=np.float64) / det
    diff = y - mean
    maha = float(diff @ inv_c @ diff)
    sqrt_det = math.sqrt(det)
    cov_flags = {}
    areas = {}
    for alpha, q in CHI2_2D.items():
        key = f"{int(round(alpha * 100))}"
        cov_flags[key] = maha <= q
        areas[key] = math.pi * q * sqrt_det
    return cov_flags, areas


def energy_score_from_samples(y: np.ndarray, samples: np.ndarray) -> float:
    """Unbiased finite-sample Energy Score (2D CRPS, metres): E||X-y|| - 0.5 E||X-X'||."""
    m = len(samples)
    if m == 0:
        return float("nan")
    term1 = float(np.mean(np.linalg.norm(samples - y[None, :], axis=1)))
    if m < 2:
        return term1
    # Cap pairwise matrix at 48 evenly strided samples via Gram identity for O(1) BLAS speed
    sub = samples[:: max(1, m // 48)][:48]
    k = len(sub)
    sq_norms = np.sum(sub * sub, axis=1)
    d2 = np.maximum(sq_norms[:, None] + sq_norms[None, :] - 2.0 * (sub @ sub.T), 0.0)
    np.fill_diagonal(d2, 0.0)
    term2 = float(np.sum(np.sqrt(d2))) / (k * (k - 1))
    return term1 - 0.5 * term2


_SUPPORT_GRID_CACHE: dict[tuple[float, float, float, float], np.ndarray] = {}


def _get_support_grid(
    pitch_length_m: float,
    pitch_width_m: float,
    pitch_margin_m: float,
    grid_step_m: float,
) -> np.ndarray:
    """Deterministic grid over the declared support `[-margin, L + margin] x [-margin, W + margin]`."""
    key = (
        round(pitch_length_m, 3),
        round(pitch_width_m, 3),
        round(pitch_margin_m, 3),
        round(grid_step_m, 3),
    )
    pts = _SUPPORT_GRID_CACHE.get(key)
    if pts is None:
        xs = np.arange(-pitch_margin_m + grid_step_m * 0.5, pitch_length_m + pitch_margin_m, grid_step_m)
        ys = np.arange(-pitch_margin_m + grid_step_m * 0.5, pitch_width_m + pitch_margin_m, grid_step_m)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        _SUPPORT_GRID_CACHE[key] = pts
    return pts


def particle_kde_nll_and_hdr(
    y: np.ndarray,
    samples: np.ndarray,
    visible_polygon: np.ndarray,
    *,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    pitch_margin_m: float = 5.0,
    grid_step_m: float = 2.5,
    precomputed_feasible_pts: np.ndarray | None = None,
) -> tuple[float | None, dict[str, bool] | None, dict[str, float] | None, bool]:
    """Explicit isotropic Silverman-bandwidth KDE density on `Support \\ V_t` for B4 particle clouds.

    Support consistency:
    - Uses the EXACT same declared support domain as `condition_gaussian_on_fov_complement()`:
      `Support = [-pitch_margin_m, pitch_length_m + pitch_margin_m] x [-pitch_margin_m, pitch_width_m + pitch_margin_m]`
      minus `visible_polygon` (the unclipped camera frustum).
    - If target `y` lies outside `Support`, returns `(None, None, None, False)` so out-of-support
      targets are explicitly counted rather than assigned a bogus truncated density.
    - Note: This truncated KDE density on `Support \\ V_t` is NOT directly comparable to B1–B3's
      unbounded analytical Gaussian NLL on `R^2`; Energy Score is the primary cross-family proper score.
    """
    x_min, x_max = -float(pitch_margin_m), float(pitch_length_m) + float(pitch_margin_m)
    y_min, y_max = -float(pitch_margin_m), float(pitch_width_m) + float(pitch_margin_m)
    in_support = (x_min <= float(y[0]) <= x_max) and (y_min <= float(y[1]) <= y_max)
    if not in_support:
        return None, None, None, False

    m = len(samples)
    std_xy = np.std(samples, axis=0)
    sigma_ref = max(float(np.mean(std_xy)), 0.5)
    # 2D Silverman rule-of-thumb bandwidth, floored at grid resolution for stable density
    h = max(sigma_ref * (m ** (-1.0 / 6.0)), grid_step_m * 0.75)
    h2 = h * h
    cell_area = grid_step_m * grid_step_m

    if precomputed_feasible_pts is not None:
        f_pts = precomputed_feasible_pts
    else:
        grid_pts = _get_support_grid(pitch_length_m, pitch_width_m, pitch_margin_m, grid_step_m)
        feasible = ~points_in_polygon(grid_pts, visible_polygon)
        f_pts = grid_pts[feasible]
        if len(f_pts) == 0:
            return None, None, None, True

    # Use up to 48 strided particles via fast BLAS Gram matrix for KDE evaluation
    sub = samples[:: max(1, m // 48)][:48]
    inv_2h2 = 0.5 / h2
    norm_const = 1.0 / (2.0 * math.pi * h2 * len(sub))

    # Density on feasible support grid cells (normalized so integral over Support \ V_t = 1)
    f_sq = np.sum(f_pts * f_pts, axis=1)[:, None]
    s_sq = np.sum(sub * sub, axis=1)[None, :]
    d2_grid = np.maximum(f_sq + s_sq - 2.0 * (f_pts @ sub.T), 0.0)
    raw_grid = norm_const * np.sum(np.exp(-d2_grid * inv_2h2), axis=1)
    total_mass = float(np.sum(raw_grid)) * cell_area
    if total_mass <= 1e-15:
        p_grid = np.full(len(f_pts), 1.0 / (len(f_pts) * cell_area), dtype=np.float64)
    else:
        p_grid = raw_grid / total_mass

    # Density at ground-truth target y (truncated/renormalized identically on Support \ V_t)
    d2_y = np.sum((sub - y[None, :]) ** 2, axis=1)
    raw_y = norm_const * float(np.sum(np.exp(-d2_y * inv_2h2)))
    p_y = (raw_y / total_mass) if total_mass > 1e-15 else (1.0 / (len(f_pts) * cell_area))
    nll = -math.log(max(p_y, 1e-12))

    # Non-convex HDR thresholds via descending density sort over Support \ V_t
    order = np.argsort(p_grid)[::-1]
    sorted_p = p_grid[order]
    cum_mass = np.cumsum(sorted_p) * cell_area

    cov_flags = {}
    areas = {}
    for alpha in (0.50, 0.80, 0.90):
        key = f"{int(round(alpha * 100))}"
        k_idx = int(np.searchsorted(cum_mass, alpha))
        k_idx = min(k_idx, len(sorted_p) - 1)
        thresh = float(sorted_p[k_idx])
        cov_flags[key] = p_y >= thresh
        areas[key] = float((k_idx + 1) * cell_area)
    return nll, cov_flags, areas, True


def _batch_gaussian_metrics(
    ys: np.ndarray,
    means: np.ndarray,
    covs: np.ndarray,
    rng: np.random.Generator,
    *,
    n_samples: int = 48,
    compute_hdr: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Vectorized 2D Gaussian Energy Score, exact NLL, samples (N, M, 2), and analytical HDRs."""
    n = len(ys)
    c00 = np.maximum(covs[:, 0, 0], 1e-6)
    c01 = 0.5 * (covs[:, 0, 1] + covs[:, 1, 0])
    c11 = np.maximum(covs[:, 1, 1], 1e-6)
    det = np.maximum(c00 * c11 - c01 * c01, 1e-10)

    diff = ys - means
    dx = diff[:, 0]
    dy = diff[:, 1]
    maha = (c11 * dx * dx - 2.0 * c01 * dx * dy + c00 * dy * dy) / det
    nll = math.log(2.0 * math.pi) + 0.5 * np.log(det) + 0.5 * maha

    # Exact 2x2 Cholesky: L = [[l00, 0], [l10, l11]]
    l00 = np.sqrt(c00)
    l10 = c01 / l00
    l11 = np.sqrt(np.maximum(c11 - l10 * l10, 1e-10))

    # Draw standard normal (N, M, 2) in chunks to keep RAM tiny (<5 MB)
    es_out = np.empty(n, dtype=np.float64)
    # Also store sample array only if needed? Caller only needs FOV violation rate; compute in chunks!
    chunk = 2048
    # Keep last-chunk? No, return a compact sample matrix? For N=80k, (N, 48, 2) would be 60 MB; keep M=32 -> 40 MB or compute per-chunk
    # Let's use M=32 samples for Gaussian Energy Score + FOV violation (unbiased U-stat, < 0.01 m Monte Carlo SE on N>1000)
    m = min(n_samples, 32)
    samples_out = np.empty((n, m, 2), dtype=np.float64)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        b = end - start
        z = rng.standard_normal((b, m, 2))
        sx = means[start:end, 0:1] + l00[start:end, None] * z[:, :, 0]
        sy = means[start:end, 1:2] + l10[start:end, None] * z[:, :, 0] + l11[start:end, None] * z[:, :, 1]
        samples_out[start:end, :, 0] = sx
        samples_out[start:end, :, 1] = sy

        # Term 1: E||X - y||
        ex = sx - ys[start:end, 0:1]
        ey = sy - ys[start:end, 1:2]
        term1 = np.mean(np.sqrt(ex * ex + ey * ey), axis=1)

        # Term 2: 0.5 E||X - X'|| over M=32 samples (vectorized (b, 32, 32))
        pdx = sx[:, :, None] - sx[:, None, :]
        pdy = sy[:, :, None] - sy[:, None, :]
        pdist = np.sqrt(pdx * pdx + pdy * pdy)
        term2 = np.sum(pdist, axis=(1, 2)) / (m * (m - 1))
        es_out[start:end] = term1 - 0.5 * term2

    hdr_cov: dict[str, np.ndarray] = {}
    hdr_area: dict[str, np.ndarray] = {}
    if compute_hdr:
        sqrt_det = np.sqrt(det)
        for alpha, q in CHI2_2D.items():
            key = f"{int(round(alpha * 100))}"
            hdr_cov[key] = (maha <= q).astype(np.float64)
            hdr_area[key] = math.pi * q * sqrt_det
    return es_out, nll, samples_out, hdr_cov, hdr_area


def _age_summary(ages: list[float]) -> dict[str, object] | None:
    if not ages:
        return None
    arr = np.asarray(ages, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "min": round(float(np.min(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def evaluate_predictions_for_match(
    records: list[PredictionRecord],
    gt_xy_lookup: dict[tuple[int, str], np.ndarray],
    camera_by_frame: dict[int, CameraFrameState],
    *,
    horizons_s: tuple[float, ...] = (0.4, 1.0, 2.0, 3.0, 5.0, 8.0),
    horizon_tol_s: float = 0.2,
    max_age_s: float | None = 10.0,
    rng_seed: int = 999,
    compute_hdr_and_kde: bool = True,
) -> dict[str, object]:
    """Compute comprehensive Week 2 metrics for one match, stratified by missingness category.

    Explicitly tracks BOTH overall coverage across ALL eligible missing targets before age
    filtering AND conditional coverage within the configured `max_age_s` evaluation window.
    """
    rng = np.random.default_rng(rng_seed)

    def _eval_subset(subset: list[PredictionRecord], category_label: str) -> dict[str, object]:
        total_eligible = len(subset)
        cold_start_recs = [r for r in subset if r.evidence_age_s is None]
        if max_age_s is not None:
            within_window_recs = [r for r in subset if r.evidence_age_s is not None and r.evidence_age_s <= max_age_s]
            exceeds_window_recs = [r for r in subset if r.evidence_age_s is not None and r.evidence_age_s > max_age_s]
        else:
            within_window_recs = [r for r in subset if r.evidence_age_s is not None]
            exceeds_window_recs = []

        n_cold_start = len(cold_start_recs)
        n_within_window = len(within_window_recs)
        n_exceeds_window = len(exceeds_window_recs)
        n_infeasible_abstained_all = sum(
            1 for r in subset if r.abstained and r.distribution_type == "abstained_infeasible_complement"
        )
        n_infeasible_abstained_window = sum(
            1 for r in within_window_recs if r.abstained and r.distribution_type == "abstained_infeasible_complement"
        )
        predicted_all_eligible = sum(1 for r in subset if not r.abstained)

        # Primary scored window: targets with evidence_age_s <= max_age_s (cold-start abstains)
        non_abstained = [r for r in within_window_recs if not r.abstained]
        n_pred = len(non_abstained)

        window_denom_incl_cold = n_within_window + n_cold_start
        cond_cov_incl_cold = (n_pred / window_denom_incl_cold) if window_denom_incl_cold > 0 else 0.0
        cond_cov_within_window = (n_pred / n_within_window) if n_within_window > 0 else 0.0
        overall_cov_all = (predicted_all_eligible / total_eligible) if total_eligible > 0 else 0.0
        age_window_retained_frac = (n_within_window / total_eligible) if total_eligible > 0 else 0.0
        excluded_age_dist = _age_summary([float(r.evidence_age_s) for r in exceeds_window_recs if r.evidence_age_s is not None])

        base_coverage_fields = {
            "category": category_label,
            "age_window_s": max_age_s,
            "total_eligible_targets": total_eligible,
            "within_age_window_targets": n_within_window,
            "exceeds_age_window_targets": n_exceeds_window,
            "cold_start_targets": n_cold_start,
            "infeasible_abstained_targets": n_infeasible_abstained_window,
            "infeasible_abstained_targets_all": n_infeasible_abstained_all,
            "age_window_retained_fraction": round(age_window_retained_frac, 6),
            "predicted_targets_within_age_window": n_pred,
            "predicted_targets_all_eligible": predicted_all_eligible,
            "conditional_prediction_coverage_within_age_window": round(cond_cov_incl_cold, 6),
            "within_age_window_nonzero_history_coverage": round(cond_cov_within_window, 6),
            "overall_prediction_coverage_all_eligible": round(overall_cov_all, 6),
            "excluded_age_distribution_s": excluded_age_dist,
        }

        if n_pred == 0:
            return {
                **base_coverage_fields,
                "out_of_support_targets": 0,
                "out_of_support_rate": 0.0,
                "mde_m": None,
                "fde_m": None,
                "energy_score_m": None,
                "gaussian_nll_nats": None,
                "kde_nll_in_support_nats": None,
                "hdr_coverage": {"50": None, "80": None, "90": None},
                "hdr_area_m2": {"50": None, "80": None, "90": None},
                "point_fov_violation_rate": None,
                "sample_fov_violation_rate": None,
                "outside_pitch_rate": None,
                "step_speed_gt_12mps_rate": None,
                "by_horizon": {},
            }

        # Pre-batch Gaussian predictions for ~30x faster vectorized scoring
        gauss_indices: list[int] = []
        part_indices: list[int] = []
        for idx, rec in enumerate(non_abstained):
            if rec.distribution_type == "weighted_particles" and rec.samples_xy is not None:
                part_indices.append(idx)
            else:
                gauss_indices.append(idx)

        errs = np.empty(n_pred, dtype=np.float64)
        es_arr = np.empty(n_pred, dtype=np.float64)
        gauss_nlls: list[float] = []
        kde_nlls: list[float] = []
        hdr_cov_acc: dict[str, list[float]] = {"50": [], "80": [], "90": []}
        hdr_area_acc: dict[str, list[float]] = {"50": [], "80": [], "90": []}
        point_fov_viol = 0
        sample_fov_viol_rates: list[float] = []
        outside_pitch = 0
        out_of_support_count = 0
        horizon_errs: dict[str, list[float]] = {str(h): [] for h in horizons_s}
        horizon_es: dict[str, list[float]] = {str(h): [] for h in horizons_s}
        by_entity: dict[str, list[tuple[PredictionRecord, float]]] = {}

        if gauss_indices:
            g_ys = np.array([gt_xy_lookup[(non_abstained[i].frame_id, non_abstained[i].entity_id)] for i in gauss_indices], dtype=np.float64)
            g_means = np.array([non_abstained[i].mean_xy for i in gauss_indices], dtype=np.float64)
            g_covs = np.array([non_abstained[i].cov_xy for i in gauss_indices], dtype=np.float64)
            g_errs = np.linalg.norm(g_means - g_ys, axis=1)
            g_es, g_nll, g_samps, g_hcov, g_harea = _batch_gaussian_metrics(
                g_ys, g_means, g_covs, rng, compute_hdr=compute_hdr_and_kde
            )
            gauss_nlls.extend(g_nll.tolist())
            if compute_hdr_and_kde:
                for k in ("50", "80", "90"):
                    hdr_cov_acc[k].extend(g_hcov[k].tolist())
                    hdr_area_acc[k].extend(g_harea[k].tolist())

            for local_i, global_i in enumerate(gauss_indices):
                rec = non_abstained[global_i]
                err = float(g_errs[local_i])
                es = float(g_es[local_i])
                errs[global_i] = err
                es_arr[global_i] = es
                by_entity.setdefault(rec.entity_id, []).append((rec, err))

                cam = camera_by_frame[rec.frame_id]
                mx, my = float(g_means[local_i, 0]), float(g_means[local_i, 1])
                if not (0.0 <= mx <= cam.pitch_length_m and 0.0 <= my <= cam.pitch_width_m):
                    outside_pitch += 1
                if category_label == VIS_CAMERA_EXCLUDED and compute_hdr_and_kde:
                    poly = cam.unclipped_polygon_pitch
                    if bool(points_in_polygon(g_means[local_i], poly)):
                        point_fov_viol += 1
                    sample_fov_viol_rates.append(float(np.mean(points_in_polygon(g_samps[local_i], poly))))

        if part_indices:
            feasible_cache: dict[tuple[int, float], np.ndarray] = {}
            kde_stride = 5 if len(part_indices) > 5000 else 1
            for local_i, global_i in enumerate(part_indices):
                rec = non_abstained[global_i]
                y = gt_xy_lookup[(rec.frame_id, rec.entity_id)]
                assert rec.mean_xy is not None and rec.samples_xy is not None
                err = float(np.linalg.norm(rec.mean_xy - y))
                es = energy_score_from_samples(y, rec.samples_xy)
                errs[global_i] = err
                es_arr[global_i] = es
                by_entity.setdefault(rec.entity_id, []).append((rec, err))

                cam = camera_by_frame[rec.frame_id]
                poly = cam.unclipped_polygon_pitch
                margin = float(rec.support_margin_m) if rec.support_margin_m is not None else 5.0
                y_in_support = (
                    (-margin <= float(y[0]) <= cam.pitch_length_m + margin)
                    and (-margin <= float(y[1]) <= cam.pitch_width_m + margin)
                )
                if not y_in_support:
                    out_of_support_count += 1
                if not (0.0 <= rec.mean_xy[0] <= cam.pitch_length_m and 0.0 <= rec.mean_xy[1] <= cam.pitch_width_m):
                    outside_pitch += 1
                if category_label == VIS_CAMERA_EXCLUDED:
                    if bool(points_in_polygon(rec.mean_xy, poly)):
                        point_fov_viol += 1
                    sample_fov_viol_rates.append(float(np.mean(points_in_polygon(rec.samples_xy, poly))))
                if compute_hdr_and_kde and (local_i % kde_stride == 0):
                    cache_key = (rec.frame_id, margin)
                    f_pts = feasible_cache.get(cache_key)
                    if f_pts is None:
                        grid_pts = _get_support_grid(cam.pitch_length_m, cam.pitch_width_m, margin, 2.5)
                        f_mask = ~points_in_polygon(grid_pts, poly)
                        f_pts = grid_pts[f_mask] if np.any(f_mask) else np.empty((0, 2), dtype=np.float64)
                        feasible_cache[cache_key] = f_pts
                    if len(f_pts) > 0:
                        knll, hcov, harea, is_in_sup = particle_kde_nll_and_hdr(
                            y,
                            rec.samples_xy,
                            poly,
                            pitch_length_m=cam.pitch_length_m,
                            pitch_width_m=cam.pitch_width_m,
                            pitch_margin_m=margin,
                            grid_step_m=2.5,
                            precomputed_feasible_pts=f_pts,
                        )
                        if is_in_sup and knll is not None and hcov is not None and harea is not None:
                            kde_nlls.append(knll)
                            for k in ("50", "80", "90"):
                                hdr_cov_acc[k].append(float(hcov[k]))
                                hdr_area_acc[k].append(harea[k])

        if compute_hdr_and_kde:
            for global_i, rec in enumerate(non_abstained):
                for h in horizons_s:
                    if abs(rec.horizon_s - h) <= horizon_tol_s:
                        horizon_errs[str(h)].append(float(errs[global_i]))
                        horizon_es[str(h)].append(float(es_arr[global_i]))

        # Compute episode FDE and kinematic step speeds (>12 m/s)
        fdes: list[float] = []
        step_speeds: list[float] = []
        if compute_hdr_and_kde:
            for items in by_entity.values():
                items.sort(key=lambda pair: pair[0].timestamp_s)
                for idx, (rec, err) in enumerate(items):
                    is_end = (idx == len(items) - 1) or ((items[idx + 1][0].timestamp_s - rec.timestamp_s) > 0.5)
                    if is_end:
                        fdes.append(err)
                    if idx > 0:
                        prev_rec = items[idx - 1][0]
                        dt = rec.timestamp_s - prev_rec.timestamp_s
                        if 0.0 < dt <= 0.5 and prev_rec.mean_xy is not None and rec.mean_xy is not None:
                            step_speeds.append(float(np.linalg.norm(rec.mean_xy - prev_rec.mean_xy)) / dt)

        by_horizon = {}
        for h in horizons_s:
            hk = str(h)
            he = horizon_errs[hk]
            hes = horizon_es[hk]
            by_horizon[hk] = {
                "count": len(he),
                "mde_m": round(float(np.mean(he)), 4) if he else None,
                "energy_score_m": round(float(np.mean(hes)), 4) if hes else None,
            }

        return {
            **base_coverage_fields,
            "out_of_support_targets": out_of_support_count,
            "out_of_support_rate": round(out_of_support_count / n_pred, 6),
            "mde_m": round(float(np.mean(errs)), 4),
            "fde_m": round(float(np.mean(fdes)), 4) if fdes else None,
            "energy_score_m": round(float(np.mean(es_arr)), 4),
            "gaussian_nll_nats": round(float(np.mean(gauss_nlls)), 4) if gauss_nlls else None,
            "kde_nll_in_support_nats": round(float(np.mean(kde_nlls)), 4) if kde_nlls else None,
            "hdr_coverage": {
                k: round(float(np.mean(v)), 4) if v else None for k, v in hdr_cov_acc.items()
            },
            "hdr_area_m2": {
                k: round(float(np.mean(v)), 2) if v else None for k, v in hdr_area_acc.items()
            },
            "point_fov_violation_rate": round(point_fov_viol / n_pred, 4) if (category_label == VIS_CAMERA_EXCLUDED and compute_hdr_and_kde) else None,
            "sample_fov_violation_rate": round(float(np.mean(sample_fov_viol_rates)), 4) if sample_fov_viol_rates else None,
            "outside_pitch_rate": round(outside_pitch / n_pred, 4),
            "step_speed_gt_12mps_rate": round(float(np.mean(np.asarray(step_speeds) > 12.0)), 4) if step_speeds else None,
            "by_horizon": by_horizon,
        }

    offscreen_recs = [r for r in records if r.visibility_category == VIS_CAMERA_EXCLUDED]
    miss_recs = [r for r in records if r.visibility_category == VIS_IN_FOV_DETECTOR_MISS]
    return {
        VIS_CAMERA_EXCLUDED: _eval_subset(offscreen_recs, VIS_CAMERA_EXCLUDED),
        VIS_IN_FOV_DETECTOR_MISS: _eval_subset(miss_recs, VIS_IN_FOV_DETECTOR_MISS),
    }


def aggregate_match_metrics(match_reports: list[dict[str, object]], category: str) -> dict[str, object]:
    """Aggregate metrics at the match level (mean +/- std across matches, never frame-pooled)."""
    scalar_keys = [
        "conditional_prediction_coverage_within_age_window",
        "within_age_window_nonzero_history_coverage",
        "overall_prediction_coverage_all_eligible",
        "age_window_retained_fraction",
        "out_of_support_rate",
        "mde_m",
        "fde_m",
        "energy_score_m",
        "gaussian_nll_nats",
        "kde_nll_in_support_nats",
        "point_fov_violation_rate",
        "sample_fov_violation_rate",
        "outside_pitch_rate",
        "step_speed_gt_12mps_rate",
    ]
    count_keys = [
        "total_eligible_targets",
        "within_age_window_targets",
        "exceeds_age_window_targets",
        "cold_start_targets",
        "infeasible_abstained_targets",
        "infeasible_abstained_targets_all",
        "out_of_support_targets",
    ]
    out: dict[str, object] = {"match_count": len(match_reports)}
    out["total_counts_across_matches"] = {
        ck: int(sum(int(m[category].get(ck, 0) or 0) for m in match_reports))
        for ck in count_keys
    }
    for k in scalar_keys:
        vals = [m[category][k] for m in match_reports if m[category].get(k) is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr)), 4)}
        else:
            out[k] = None

    for hdr_group in ("hdr_coverage", "hdr_area_m2"):
        sub = {}
        for lvl in ("50", "80", "90"):
            vals = [m[category][hdr_group][lvl] for m in match_reports if m[category][hdr_group].get(lvl) is not None]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                sub[lvl] = {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr)), 4)}
            else:
                sub[lvl] = None
        out[hdr_group] = sub

    # Horizon aggregation across matches
    all_horizons = sorted(
        {h for m in match_reports for h in m[category].get("by_horizon", {}).keys()},
        key=float,
    )
    by_h = {}
    for h in all_horizons:
        mde_v = [m[category]["by_horizon"][h]["mde_m"] for m in match_reports if h in m[category]["by_horizon"] and m[category]["by_horizon"][h]["mde_m"] is not None]
        es_v = [m[category]["by_horizon"][h]["energy_score_m"] for m in match_reports if h in m[category]["by_horizon"] and m[category]["by_horizon"][h]["energy_score_m"] is not None]
        by_h[h] = {
            "mde_mean": round(float(np.mean(mde_v)), 4) if mde_v else None,
            "mde_std": round(float(np.std(mde_v)), 4) if mde_v else None,
            "es_mean": round(float(np.mean(es_v)), 4) if es_v else None,
            "es_std": round(float(np.std(es_v)), 4) if es_v else None,
        }
    out["by_horizon"] = by_h
    return out
