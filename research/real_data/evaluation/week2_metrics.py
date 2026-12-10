"""Week 2/3 probabilistic, calibration, kinematic, and paired match-level evaluation metrics.

Period-scoped composite key contract (Phase 1 release gate):
- Ground truth lookup: `(period, frame_id, entity_id) -> np.ndarray(2,)`
- Camera state lookup: `(period, frame_id) -> CameraFrameState`
- KDE feasible-grid cache: `(period, frame_id, margin_m, grid_step_m)`
- Episode grouping (FDE & step speed): `(period, entity_id)`

Metrics implemented:
- Point errors: MDE (metres), episode FDE (metres), horizon-stratified error.
- Proper probabilistic scores:
  * Exact analytical 2D Gaussian NLL (`gaussian_nll_nats`, unbounded on R^2, B1–B3 & in-FOV B4).
  * Truncated Silverman-bandwidth 2D KDE NLL (`kde_nll_in_support_nats`, on `Support \\ V_t`, B4).
  * Energy Score / 2D CRPS (metres) — primary strictly proper score across Gaussian and particle families.
- Formalized calibration & sharpness:
  * 50%, 80%, 90%, 95% HDR empirical coverage, signed error (`emp - nom`), absolute error (`|emp - nom|`),
    and mean HDR area (m^2), preserving the distinction between analytical Gaussian ellipses and
    numerical KDE highest-density regions on `Support \\ V_t`.
  * Stratified by missingness category, documented evidence-age bands, and prediction horizons.
- Full denominator reconciliation and explicit KDE/HDR subsampling telemetry.
- Match-level macro aggregation (`mean +/- std`) and paired per-match comparisons.
"""

from __future__ import annotations

import math
import numpy as np

from baselines.contract import PredictionRecord
from visibility.camera import points_in_polygon
from visibility.policies import CameraFrameState
from visibility.visibility_sim import VIS_CAMERA_EXCLUDED, VIS_IN_FOV_DETECTOR_MISS

# 2D chi-square quantiles: -2 * ln(1 - alpha)
CHI2_2D: dict[float, float] = {
    0.50: 1.3862943611198906,
    0.80: 3.2188758248682006,
    0.90: 4.605170185988092,
    0.95: 5.991464547107979,
}

HDR_LEVELS: tuple[str, ...] = ("50", "80", "90", "95")
HDR_NOMINAL: dict[str, float] = {"50": 0.50, "80": 0.80, "90": 0.90, "95": 0.95}

# Documented evidence-age bands (left-open, right-closed: (lo, hi])
DEFAULT_AGE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("(0,1]s", 0.0, 1.0),
    ("(1,3]s", 1.0, 3.0),
    ("(3,5]s", 3.0, 5.0),
    ("(5,10]s", 5.0, 10.0),
    ("(10,20]s", 10.0, 20.0),
)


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
    """Exact analytical 50%/80%/90%/95% HDR ellipse membership and area (m^2) for a 2D Gaussian."""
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


def energy_score_from_samples(
    y: np.ndarray,
    samples: np.ndarray,
    *,
    pairwise_cap: int = 64,
) -> float:
    """Unbiased finite-sample Energy Score (2D CRPS, metres): E||X-y|| - 0.5 E||X-X'||.

    When `m > pairwise_cap`, selects `pairwise_cap` evenly spaced quantile indices spanning
    `[0, m - 1]` inclusive (`np.linspace`) so ordered particle clouds from systematic resampling
    never suffer tail truncation.
    """
    m = len(samples)
    if m == 0:
        return float("nan")
    term1 = float(np.mean(np.linalg.norm(samples - y[None, :], axis=1)))
    if m < 2:
        return term1
    if pairwise_cap > 0 and m > pairwise_cap:
        idx = np.linspace(0, m - 1, pairwise_cap, dtype=int)
        sub = samples[idx]
    else:
        sub = samples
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
    particle_cap: int = 64,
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

    if particle_cap > 0 and m > particle_cap:
        sub = samples[np.linspace(0, m - 1, particle_cap, dtype=int)]
    else:
        sub = samples
    inv_2h2 = 0.5 / h2
    norm_const = 1.0 / (2.0 * math.pi * h2 * len(sub))

    f_sq = np.sum(f_pts * f_pts, axis=1)[:, None]
    s_sq = np.sum(sub * sub, axis=1)[None, :]
    d2_grid = np.maximum(f_sq + s_sq - 2.0 * (f_pts @ sub.T), 0.0)
    raw_grid = norm_const * np.sum(np.exp(-d2_grid * inv_2h2), axis=1)
    total_mass = float(np.sum(raw_grid)) * cell_area
    if total_mass <= 1e-15:
        p_grid = np.full(len(f_pts), 1.0 / (len(f_pts) * cell_area), dtype=np.float64)
    else:
        p_grid = raw_grid / total_mass

    d2_y = np.sum((sub - y[None, :]) ** 2, axis=1)
    raw_y = norm_const * float(np.sum(np.exp(-d2_y * inv_2h2)))
    p_y = (raw_y / total_mass) if total_mass > 1e-15 else (1.0 / (len(f_pts) * cell_area))
    nll = -math.log(max(p_y, 1e-12))

    order = np.argsort(p_grid)[::-1]
    sorted_p = p_grid[order]
    cum_mass = np.cumsum(sorted_p) * cell_area

    cov_flags = {}
    areas = {}
    for alpha in (0.50, 0.80, 0.90, 0.95):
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
    n_samples: int = 32,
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

    l00 = np.sqrt(c00)
    l10 = c01 / l00
    l11 = np.sqrt(np.maximum(c11 - l10 * l10, 1e-10))

    es_out = np.empty(n, dtype=np.float64)
    m = max(2, int(n_samples))
    # Adapt chunk size to keep peak pairwise memory < 32 MB even at large M (e.g. M=256/512)
    chunk = max(32, min(2048, int(4_000_000 // max(m * m, 1))))
    # Store up to 32 samples per target for FOV violation check to keep memory bounded
    store_m = min(m, 32)
    samples_out = np.empty((n, store_m, 2), dtype=np.float64)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        b = end - start
        z = rng.standard_normal((b, m, 2))
        sx = means[start:end, 0:1] + l00[start:end, None] * z[:, :, 0]
        sy = means[start:end, 1:2] + l10[start:end, None] * z[:, :, 0] + l11[start:end, None] * z[:, :, 1]
        samples_out[start:end, :, 0] = sx[:, :store_m]
        samples_out[start:end, :, 1] = sy[:, :store_m]

        ex = sx - ys[start:end, 0:1]
        ey = sy - ys[start:end, 1:2]
        term1 = np.mean(np.sqrt(ex * ex + ey * ey), axis=1)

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


def _summarize_hdr_block(
    cov_acc: dict[str, list[float]],
    area_acc: dict[str, list[float]],
) -> tuple[dict[str, float | None], dict[str, float | None], dict[str, float | None], dict[str, float | None]]:
    cov_out: dict[str, float | None] = {}
    signed_out: dict[str, float | None] = {}
    abs_out: dict[str, float | None] = {}
    area_out: dict[str, float | None] = {}
    for lvl in HDR_LEVELS:
        vals = cov_acc.get(lvl, [])
        avals = area_acc.get(lvl, [])
        if vals:
            emp = float(np.mean(vals))
            nom = HDR_NOMINAL[lvl]
            cov_out[lvl] = round(emp, 4)
            signed_out[lvl] = round(emp - nom, 4)
            abs_out[lvl] = round(abs(emp - nom), 4)
            area_out[lvl] = round(float(np.mean(avals)), 2) if avals else None
        else:
            cov_out[lvl] = None
            signed_out[lvl] = None
            abs_out[lvl] = None
            area_out[lvl] = None
    return cov_out, signed_out, abs_out, area_out


def validate_metric_denominators(cat_report: dict[str, object]) -> None:
    """Strictly verify exact coverage and metric denominator reconciliation; raise ValueError on mismatch."""
    total = int(cat_report["total_eligible_targets"])
    cold = int(cat_report["cold_start_targets"])
    within = int(cat_report["within_age_window_targets"])
    exceeds = int(cat_report["exceeds_age_window_targets"])
    if total != cold + within + exceeds:
        raise ValueError(
            f"Target partition mismatch: total_eligible={total} != "
            f"cold_start({cold}) + within_window({within}) + exceeds_window({exceeds})"
        )

    pred_win = int(cat_report["predicted_targets_within_age_window"])
    abst_win = int(cat_report["explicitly_abstained_within_age_window"])
    if pred_win + abst_win != within:
        raise ValueError(
            f"Age-window prediction partition mismatch: predicted({pred_win}) + "
            f"abstained_in_window({abst_win}) != within_age_window_targets({within})"
        )

    pred_all = int(cat_report["predicted_targets_all_eligible"])
    abst_all = int(cat_report["explicitly_abstained_all_eligible"])
    if pred_all + abst_all != total:
        raise ValueError(
            f"All-eligible prediction partition mismatch: predicted_all({pred_all}) + "
            f"abstained_all({abst_all}) != total_eligible_targets({total})"
        )

    infeas_win = int(cat_report["infeasible_abstained_targets"])
    if infeas_win > abst_win:
        raise ValueError(f"infeasible_abstained_targets ({infeas_win}) > abstained_in_window ({abst_win})")

    denoms = cat_report.get("metric_denominators", {})
    if isinstance(denoms, dict):
        if int(denoms.get("mde_m", 0)) != pred_win:
            raise ValueError(f"MDE denominator ({denoms.get('mde_m')}) != predicted_targets_within_age_window ({pred_win})")
        if int(denoms.get("energy_score_m", 0)) != pred_win:
            raise ValueError(f"Energy Score denominator ({denoms.get('energy_score_m')}) != predicted_targets_within_age_window ({pred_win})")

    kde_sub = cat_report.get("kde_subsampling")
    if isinstance(kde_sub, dict):
        elig_p = int(kde_sub["eligible_particle_predictions"])
        scored_p = int(kde_sub["scored_by_kde_hdr"])
        if scored_p > elig_p:
            raise ValueError(f"KDE scored ({scored_p}) > eligible particle predictions ({elig_p})")


def evaluate_predictions_for_match(
    records: list[PredictionRecord],
    gt_xy_lookup: dict[tuple[int, int, str], np.ndarray],
    camera_by_frame: dict[tuple[int, int], CameraFrameState],
    *,
    horizons_s: tuple[float, ...] = (0.4, 1.0, 2.0, 3.0, 5.0, 8.0),
    horizon_tol_s: float = 0.2,
    max_age_s: float | None = 10.0,
    rng_seed: int = 999,
    compute_hdr_and_kde: bool = True,
    gauss_mc_samples: int = 32,
    particle_es_cap: int = 64,
    kde_stride: int | None = None,
    kde_selection_method: str = "systematic_stride",
    kde_selection_seed: int | None = None,
    kde_grid_step_m: float = 2.5,
) -> dict[str, object]:
    """Compute comprehensive Week 2/3 metrics for one match using explicit period-scoped composite keys.

    Keys:
      - `gt_xy_lookup`: `(period, frame_id, entity_id)` -> `(2,)` array
      - `camera_by_frame`: `(period, frame_id)` -> `CameraFrameState`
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
        abstained_all_eligible = total_eligible - predicted_all_eligible

        non_abstained = [r for r in within_window_recs if not r.abstained]
        n_pred = len(non_abstained)
        abstained_in_window = n_within_window - n_pred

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
            "explicitly_abstained_within_age_window": abstained_in_window,
            "explicitly_abstained_all_eligible": abstained_all_eligible,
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
            empty_hdr = {lvl: None for lvl in HDR_LEVELS}
            rep = {
                **base_coverage_fields,
                "hdr_construction": "none",
                "kde_subsampling": {
                    "eligible_particle_predictions": 0,
                    "scored_by_kde_hdr": 0,
                    "subsampling_stride": 1,
                    "selection_method": "none",
                    "selection_seed": None,
                    "grid_step_m": kde_grid_step_m,
                },
                "metric_denominators": {
                    "mde_m": 0,
                    "energy_score_m": 0,
                    "fde_m": 0,
                    "step_speed_gt_12mps_rate": 0,
                    "gaussian_nll_nats": 0,
                    "kde_nll_in_support_nats": 0,
                    "hdr_coverage": 0,
                    "point_fov_violation_rate": 0,
                    "sample_fov_violation_rate": 0,
                },
                "out_of_support_targets": 0,
                "out_of_support_rate": 0.0,
                "mde_m": None,
                "fde_m": None,
                "energy_score_m": None,
                "gaussian_nll_nats": None,
                "kde_nll_in_support_nats": None,
                "hdr_coverage": dict(empty_hdr),
                "hdr_signed_error": dict(empty_hdr),
                "hdr_abs_error": dict(empty_hdr),
                "hdr_area_m2": dict(empty_hdr),
                "point_fov_violation_rate": None,
                "sample_fov_violation_rate": None,
                "outside_pitch_rate": None,
                "step_speed_gt_12mps_rate": None,
                "by_horizon": {},
                "calibration_by_age_band": {},
            }
            validate_metric_denominators(rep)
            return rep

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
        hdr_cov_acc: dict[str, list[float]] = {lvl: [] for lvl in HDR_LEVELS}
        hdr_area_acc: dict[str, list[float]] = {lvl: [] for lvl in HDR_LEVELS}
        # Per-prediction HDR cache for age-band & horizon calibration stratification
        per_pred_hdr_cov: list[dict[str, float] | None] = [None] * n_pred
        per_pred_hdr_area: list[dict[str, float] | None] = [None] * n_pred

        point_fov_viol = 0
        sample_fov_viol_rates: list[float] = []
        outside_pitch = 0
        out_of_support_count = 0
        # Phase 1 composite key: group episodes by (period, entity_id) so periods NEVER interleave!
        by_period_entity: dict[tuple[int, str], list[tuple[PredictionRecord, float]]] = {}

        if gauss_indices:
            g_ys = np.array(
                [gt_xy_lookup[(non_abstained[i].period, non_abstained[i].frame_id, non_abstained[i].entity_id)] for i in gauss_indices],
                dtype=np.float64,
            )
            g_means = np.array([non_abstained[i].mean_xy for i in gauss_indices], dtype=np.float64)
            g_covs = np.array([non_abstained[i].cov_xy for i in gauss_indices], dtype=np.float64)
            g_errs = np.linalg.norm(g_means - g_ys, axis=1)
            g_es, g_nll, g_samps, g_hcov, g_harea = _batch_gaussian_metrics(
                g_ys, g_means, g_covs, rng, n_samples=gauss_mc_samples, compute_hdr=compute_hdr_and_kde
            )
            gauss_nlls.extend(g_nll.tolist())
            if compute_hdr_and_kde:
                for lvl in HDR_LEVELS:
                    hdr_cov_acc[lvl].extend(g_hcov[lvl].tolist())
                    hdr_area_acc[lvl].extend(g_harea[lvl].tolist())

            for local_i, global_i in enumerate(gauss_indices):
                rec = non_abstained[global_i]
                err = float(g_errs[local_i])
                es = float(g_es[local_i])
                errs[global_i] = err
                es_arr[global_i] = es
                by_period_entity.setdefault((rec.period, rec.entity_id), []).append((rec, err))
                if compute_hdr_and_kde:
                    per_pred_hdr_cov[global_i] = {lvl: float(g_hcov[lvl][local_i]) for lvl in HDR_LEVELS}
                    per_pred_hdr_area[global_i] = {lvl: float(g_harea[lvl][local_i]) for lvl in HDR_LEVELS}

                cam = camera_by_frame[(rec.period, rec.frame_id)]
                mx, my = float(g_means[local_i, 0]), float(g_means[local_i, 1])
                if not (0.0 <= mx <= cam.pitch_length_m and 0.0 <= my <= cam.pitch_width_m):
                    outside_pitch += 1
                if category_label == VIS_CAMERA_EXCLUDED and compute_hdr_and_kde:
                    poly = cam.unclipped_polygon_pitch
                    if bool(points_in_polygon(g_means[local_i], poly)):
                        point_fov_viol += 1
                    sample_fov_viol_rates.append(float(np.mean(points_in_polygon(g_samps[local_i], poly))))

        eff_kde_stride = 1
        eff_kde_method = "none"
        eff_kde_seed: int | None = None
        kde_scored_count = 0

        if part_indices:
            # Phase 1 composite key: (period, frame_id, margin_m, grid_step_m)
            feasible_cache: dict[tuple[int, int, float, float], np.ndarray] = {}
            n_part = len(part_indices)
            eff_kde_stride = int(kde_stride) if kde_stride is not None else (5 if n_part > 5000 else 1)
            eff_kde_stride = max(1, eff_kde_stride)

            if not compute_hdr_and_kde:
                selected_local: set[int] = set()
                eff_kde_method = "disabled"
            elif kde_selection_method == "full" or eff_kde_stride == 1:
                selected_local = set(range(n_part))
                eff_kde_method = "full"
                eff_kde_stride = 1
            elif kde_selection_method == "seeded_random":
                eff_kde_seed = int(kde_selection_seed) if kde_selection_seed is not None else int(rng_seed + 17)
                sel_rng = np.random.default_rng(eff_kde_seed)
                k_sel = max(1, int(math.ceil(n_part / eff_kde_stride)))
                selected_local = set(int(i) for i in sel_rng.choice(n_part, size=min(k_sel, n_part), replace=False))
                eff_kde_method = "seeded_random"
            else:
                selected_local = set(range(0, n_part, eff_kde_stride))
                eff_kde_method = "systematic_stride"

            for local_i, global_i in enumerate(part_indices):
                rec = non_abstained[global_i]
                y = gt_xy_lookup[(rec.period, rec.frame_id, rec.entity_id)]
                assert rec.mean_xy is not None and rec.samples_xy is not None
                err = float(np.linalg.norm(rec.mean_xy - y))
                es = energy_score_from_samples(y, rec.samples_xy, pairwise_cap=particle_es_cap)
                errs[global_i] = err
                es_arr[global_i] = es
                by_period_entity.setdefault((rec.period, rec.entity_id), []).append((rec, err))

                cam = camera_by_frame[(rec.period, rec.frame_id)]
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
                if compute_hdr_and_kde and (local_i in selected_local):
                    cache_key = (rec.period, rec.frame_id, margin, kde_grid_step_m)
                    f_pts = feasible_cache.get(cache_key)
                    if f_pts is None:
                        grid_pts = _get_support_grid(cam.pitch_length_m, cam.pitch_width_m, margin, kde_grid_step_m)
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
                            grid_step_m=kde_grid_step_m,
                            precomputed_feasible_pts=f_pts,
                        )
                        if is_in_sup and knll is not None and hcov is not None and harea is not None:
                            kde_scored_count += 1
                            kde_nlls.append(knll)
                            per_pred_hdr_cov[global_i] = {lvl: float(hcov[lvl]) for lvl in HDR_LEVELS}
                            per_pred_hdr_area[global_i] = {lvl: float(harea[lvl]) for lvl in HDR_LEVELS}
                            for lvl in HDR_LEVELS:
                                hdr_cov_acc[lvl].append(float(hcov[lvl]))
                                hdr_area_acc[lvl].append(harea[lvl])

        # Horizon & evidence-age-band stratification
        horizon_errs: dict[str, list[float]] = {str(h): [] for h in horizons_s}
        horizon_es: dict[str, list[float]] = {str(h): [] for h in horizons_s}
        horizon_hdr_cov: dict[str, dict[str, list[float]]] = {str(h): {lvl: [] for lvl in HDR_LEVELS} for h in horizons_s}
        horizon_hdr_area: dict[str, dict[str, list[float]]] = {str(h): {lvl: [] for lvl in HDR_LEVELS} for h in horizons_s}

        age_band_errs: dict[str, list[float]] = {lbl: [] for lbl, _, _ in DEFAULT_AGE_BANDS}
        age_band_es: dict[str, list[float]] = {lbl: [] for lbl, _, _ in DEFAULT_AGE_BANDS}
        age_band_hdr_cov: dict[str, dict[str, list[float]]] = {lbl: {lvl: [] for lvl in HDR_LEVELS} for lbl, _, _ in DEFAULT_AGE_BANDS}
        age_band_hdr_area: dict[str, dict[str, list[float]]] = {lbl: {lvl: [] for lvl in HDR_LEVELS} for lbl, _, _ in DEFAULT_AGE_BANDS}

        if compute_hdr_and_kde:
            for global_i, rec in enumerate(non_abstained):
                hcov_i = per_pred_hdr_cov[global_i]
                harea_i = per_pred_hdr_area[global_i]
                for h in horizons_s:
                    if abs(rec.horizon_s - h) <= horizon_tol_s:
                        hk = str(h)
                        horizon_errs[hk].append(float(errs[global_i]))
                        horizon_es[hk].append(float(es_arr[global_i]))
                        if hcov_i is not None and harea_i is not None:
                            for lvl in HDR_LEVELS:
                                horizon_hdr_cov[hk][lvl].append(hcov_i[lvl])
                                horizon_hdr_area[hk][lvl].append(harea_i[lvl])
                age_val = rec.evidence_age_s
                if age_val is not None:
                    for lbl, lo, hi in DEFAULT_AGE_BANDS:
                        if lo < age_val <= hi:
                            age_band_errs[lbl].append(float(errs[global_i]))
                            age_band_es[lbl].append(float(es_arr[global_i]))
                            if hcov_i is not None and harea_i is not None:
                                for lvl in HDR_LEVELS:
                                    age_band_hdr_cov[lbl][lvl].append(hcov_i[lvl])
                                    age_band_hdr_area[lbl][lvl].append(harea_i[lvl])
                            break

        # Compute episode FDE and kinematic step speeds strictly within each (period, entity_id)
        fdes: list[float] = []
        step_speeds: list[float] = []
        if compute_hdr_and_kde:
            for items in by_period_entity.values():
                items.sort(key=lambda pair: (pair[0].timestamp_s, pair[0].frame_id))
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
            h_cov, h_signed, h_abs, h_area = _summarize_hdr_block(horizon_hdr_cov[hk], horizon_hdr_area[hk])
            by_horizon[hk] = {
                "count": len(he),
                "hdr_count": len(horizon_hdr_cov[hk]["90"]),
                "mde_m": round(float(np.mean(he)), 4) if he else None,
                "energy_score_m": round(float(np.mean(hes)), 4) if hes else None,
                "hdr_coverage": h_cov,
                "hdr_signed_error": h_signed,
                "hdr_abs_error": h_abs,
                "hdr_area_m2": h_area,
            }

        cal_by_age_band = {}
        for lbl, _, _ in DEFAULT_AGE_BANDS:
            ae = age_band_errs[lbl]
            aes = age_band_es[lbl]
            if not ae:
                continue
            a_cov, a_signed, a_abs, a_area = _summarize_hdr_block(age_band_hdr_cov[lbl], age_band_hdr_area[lbl])
            cal_by_age_band[lbl] = {
                "count": len(ae),
                "hdr_count": len(age_band_hdr_cov[lbl]["90"]),
                "mde_m": round(float(np.mean(ae)), 4),
                "energy_score_m": round(float(np.mean(aes)), 4),
                "hdr_coverage": a_cov,
                "hdr_signed_error": a_signed,
                "hdr_abs_error": a_abs,
                "hdr_area_m2": a_area,
            }

        hdr_cov_sum, hdr_signed_sum, hdr_abs_sum, hdr_area_sum = _summarize_hdr_block(hdr_cov_acc, hdr_area_acc)
        if part_indices and not gauss_indices:
            hdr_construction = "numerical_kde_grid_on_support_complement"
        elif gauss_indices and not part_indices:
            hdr_construction = "analytical_gaussian_ellipse"
        else:
            hdr_construction = "mixed_gaussian_and_kde"

        rep = {
            **base_coverage_fields,
            "hdr_construction": hdr_construction,
            "kde_subsampling": {
                "eligible_particle_predictions": len(part_indices),
                "scored_by_kde_hdr": kde_scored_count,
                "subsampling_stride": eff_kde_stride if part_indices else 1,
                "selection_method": eff_kde_method if part_indices else "not_applicable",
                "selection_seed": eff_kde_seed,
                "grid_step_m": kde_grid_step_m,
            },
            "metric_denominators": {
                "mde_m": n_pred,
                "energy_score_m": n_pred,
                "fde_m": len(fdes),
                "step_speed_gt_12mps_rate": len(step_speeds),
                "gaussian_nll_nats": len(gauss_nlls),
                "kde_nll_in_support_nats": len(kde_nlls),
                "hdr_coverage": len(hdr_cov_acc["90"]),
                "point_fov_violation_rate": n_pred if (category_label == VIS_CAMERA_EXCLUDED and compute_hdr_and_kde) else 0,
                "sample_fov_violation_rate": len(sample_fov_viol_rates),
            },
            "out_of_support_targets": out_of_support_count,
            "out_of_support_rate": round(out_of_support_count / n_pred, 6),
            "mde_m": round(float(np.mean(errs)), 4),
            "fde_m": round(float(np.mean(fdes)), 4) if fdes else None,
            "energy_score_m": round(float(np.mean(es_arr)), 4),
            "gaussian_nll_nats": round(float(np.mean(gauss_nlls)), 4) if gauss_nlls else None,
            "kde_nll_in_support_nats": round(float(np.mean(kde_nlls)), 4) if kde_nlls else None,
            "hdr_coverage": hdr_cov_sum,
            "hdr_signed_error": hdr_signed_sum,
            "hdr_abs_error": hdr_abs_sum,
            "hdr_area_m2": hdr_area_sum,
            "point_fov_violation_rate": round(point_fov_viol / n_pred, 4) if (category_label == VIS_CAMERA_EXCLUDED and compute_hdr_and_kde) else None,
            "sample_fov_violation_rate": round(float(np.mean(sample_fov_viol_rates)), 4) if sample_fov_viol_rates else None,
            "outside_pitch_rate": round(outside_pitch / n_pred, 4),
            "step_speed_gt_12mps_rate": round(float(np.mean(np.asarray(step_speeds) > 12.0)), 4) if step_speeds else None,
            "by_horizon": by_horizon,
            "calibration_by_age_band": cal_by_age_band,
        }
        validate_metric_denominators(rep)
        return rep

    offscreen_recs = [r for r in records if r.visibility_category == VIS_CAMERA_EXCLUDED]
    miss_recs = [r for r in records if r.visibility_category == VIS_IN_FOV_DETECTOR_MISS]
    return {
        VIS_CAMERA_EXCLUDED: _eval_subset(offscreen_recs, VIS_CAMERA_EXCLUDED),
        VIS_IN_FOV_DETECTOR_MISS: _eval_subset(miss_recs, VIS_IN_FOV_DETECTOR_MISS),
    }


def aggregate_match_metrics(match_reports: list[dict[str, object]], category: str) -> dict[str, object]:
    """Aggregate metrics at the match level (match-macro mean +/- std across matches, never frame-pooled)."""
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
        "explicitly_abstained_within_age_window",
        "explicitly_abstained_all_eligible",
        "infeasible_abstained_targets",
        "infeasible_abstained_targets_all",
        "out_of_support_targets",
    ]
    out: dict[str, object] = {"match_count": len(match_reports)}
    out["total_counts_across_matches"] = {
        ck: int(sum(int(m[category].get(ck, 0) or 0) for m in match_reports))
        for ck in count_keys
    }
    # Aggregate KDE subsampling denominators transparently
    kde_elig_sum = int(sum(int(m[category].get("kde_subsampling", {}).get("eligible_particle_predictions", 0) or 0) for m in match_reports))
    kde_scored_sum = int(sum(int(m[category].get("kde_subsampling", {}).get("scored_by_kde_hdr", 0) or 0) for m in match_reports))
    out["kde_subsampling_totals"] = {
        "eligible_particle_predictions": kde_elig_sum,
        "scored_by_kde_hdr": kde_scored_sum,
    }
    for k in scalar_keys:
        vals = [m[category][k] for m in match_reports if m[category].get(k) is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr)), 4)}
        else:
            out[k] = None

    for hdr_group in ("hdr_coverage", "hdr_signed_error", "hdr_abs_error", "hdr_area_m2"):
        sub = {}
        for lvl in HDR_LEVELS:
            vals = [m[category][hdr_group][lvl] for m in match_reports if m[category].get(hdr_group, {}).get(lvl) is not None]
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
        c90_v = [m[category]["by_horizon"][h]["hdr_coverage"]["90"] for m in match_reports if h in m[category]["by_horizon"] and m[category]["by_horizon"][h].get("hdr_coverage", {}).get("90") is not None]
        by_h[h] = {
            "mde_mean": round(float(np.mean(mde_v)), 4) if mde_v else None,
            "mde_std": round(float(np.std(mde_v)), 4) if mde_v else None,
            "es_mean": round(float(np.mean(es_v)), 4) if es_v else None,
            "es_std": round(float(np.std(es_v)), 4) if es_v else None,
            "hdr90_cov_mean": round(float(np.mean(c90_v)), 4) if c90_v else None,
        }
    out["by_horizon"] = by_h

    # Age-band calibration aggregation across matches (match-macro)
    all_bands = [lbl for lbl, _, _ in DEFAULT_AGE_BANDS if any(lbl in m[category].get("calibration_by_age_band", {}) for m in match_reports)]
    by_band = {}
    for lbl in all_bands:
        band_entries = [m[category]["calibration_by_age_band"][lbl] for m in match_reports if lbl in m[category].get("calibration_by_age_band", {})]
        cov_s = {}
        err_s = {}
        area_s = {}
        for lvl in HDR_LEVELS:
            cv = [b["hdr_coverage"][lvl] for b in band_entries if b["hdr_coverage"].get(lvl) is not None]
            ev = [b["hdr_signed_error"][lvl] for b in band_entries if b["hdr_signed_error"].get(lvl) is not None]
            av = [b["hdr_area_m2"][lvl] for b in band_entries if b["hdr_area_m2"].get(lvl) is not None]
            cov_s[lvl] = round(float(np.mean(cv)), 4) if cv else None
            err_s[lvl] = round(float(np.mean(ev)), 4) if ev else None
            area_s[lvl] = round(float(np.mean(av)), 2) if av else None
        by_band[lbl] = {
            "match_count": len(band_entries),
            "total_count": int(sum(int(b["count"]) for b in band_entries)),
            "mde_mean": round(float(np.mean([b["mde_m"] for b in band_entries])), 4),
            "es_mean": round(float(np.mean([b["energy_score_m"] for b in band_entries])), 4),
            "hdr_coverage_mean": cov_s,
            "hdr_signed_error_mean": err_s,
            "hdr_area_m2_mean": area_s,
        }
    out["calibration_by_age_band"] = by_band
    return out


def compute_paired_match_comparisons(
    match_ids: list[str],
    reports_a: list[dict[str, object]],
    reports_b: list[dict[str, object]],
    *,
    method_a: str,
    method_b: str,
    category: str = VIS_CAMERA_EXCLUDED,
    n_bootstrap: int = 2000,
    seed: int = 202603,
) -> dict[str, object]:
    """Compute paired per-match differences `A - B` (negative favors A for lower-is-better metrics).

    Match-level bootstrap intervals are explicitly labeled exploratory because sample sizes are small
    (`N=7` DFL matches, `N=3` Metrica matches); no population-level statistical significance is claimed.
    """
    if not (len(match_ids) == len(reports_a) == len(reports_b)):
        raise ValueError("match_ids, reports_a, and reports_b must have equal length")

    def _extract(rep: dict[str, object], metric_name: str) -> float | None:
        cat = rep[category]
        if metric_name == "mde_8s_m":
            return cat.get("by_horizon", {}).get("8.0", {}).get("mde_m")
        if metric_name == "hdr90_abs_error":
            return cat.get("hdr_abs_error", {}).get("90")
        if metric_name == "hdr90_area_m2":
            return cat.get("hdr_area_m2", {}).get("90")
        return cat.get(metric_name)

    metrics = ("mde_m", "fde_m", "energy_score_m", "mde_8s_m", "hdr90_abs_error", "hdr90_area_m2")
    rng = np.random.default_rng(seed)
    n = len(match_ids)
    out: dict[str, object] = {
        "comparison": f"{method_a} minus {method_b}",
        "method_a": method_a,
        "method_b": method_b,
        "category": category,
        "match_count": n,
        "interpretation_note": (
            "Negative difference (`A - B < 0`) favors method_a on all listed lower-is-better metrics. "
            "Exploratory match-level bootstrap intervals reflect small-sample dispersion (N=7 DFL / N=3 Metrica) "
            "and must NOT be interpreted as population-level statistical significance."
        ),
        "metrics": {},
    }

    for m_name in metrics:
        pairs = []
        diffs = []
        for mid, ra, rb in zip(match_ids, reports_a, reports_b):
            va = _extract(ra, m_name)
            vb = _extract(rb, m_name)
            if va is not None and vb is not None:
                d = float(va) - float(vb)
                pairs.append({"match_id": mid, "a": round(float(va), 4), "b": round(float(vb), 4), "diff_a_minus_b": round(d, 4)})
                diffs.append(d)
        if not diffs:
            out["metrics"][m_name] = None
            continue
        arr = np.asarray(diffs, dtype=np.float64)
        # Exploratory match-level nonparametric bootstrap over matches (never frames!)
        boot_idx = rng.integers(0, len(arr), size=(n_bootstrap, len(arr)))
        boot_means = np.mean(arr[boot_idx], axis=1)
        ci_lo = float(np.percentile(boot_means, 2.5))
        ci_hi = float(np.percentile(boot_means, 97.5))
        out["metrics"][m_name] = {
            "n_matches": int(len(arr)),
            "mean_diff": round(float(np.mean(arr)), 4),
            "std_diff": round(float(np.std(arr)), 4),
            "median_diff": round(float(np.median(arr)), 4),
            "min_diff": round(float(np.min(arr)), 4),
            "max_diff": round(float(np.max(arr)), 4),
            "n_a_better": int(np.sum(arr < -1e-9)),
            "n_b_better": int(np.sum(arr > 1e-9)),
            "n_tied": int(np.sum(np.abs(arr) <= 1e-9)),
            "exploratory_match_bootstrap_95pct_interval": [round(ci_lo, 4), round(ci_hi, 4)],
            "exploratory_only": True,
            "per_match": pairs,
        }
    return out
