"""Week 5.1 Scientific Closure Audit.

Executes three quantitative closure audits without modifying any locked Week 2–5 benchmark files:
1. Extended `p_det` train-only DFL LOMO tuning into `[0.50..0.99]` (with zero Metrica tuning),
   reporting off-screen positional/NLL/FOV gains vs. in-FOV detector-miss trade-offs separately.
2. Numerical convergence audit: `9x9` vs `13x13` vs `17x17` Gauss-Hermite quadrature (and dense
   `101x101` brute-force integration reference) across 4 synthetic regimes + 1,000 real J03WMX P2
   records, plus `25x25` vs `41x41` vs `61x61` local-grid HDR convergence.
3. Stronger temporally smooth camera negative controls across all 10 matches:
   `NC_circular_shift_camera_60s` and `NC_block_permute_camera_30s` vs. existing full permutation
   `NC_shuffled_camera_neg_ev`.

Writes compact JSON to Git-ignored `data/external/normalized/week5_outputs/week5_1_closure_audit.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.context import B5Config, B5_TEAM_METHOD_ID
from baselines.kinematic import B2Config
from baselines.negative_evidence import (
    NegativeEvidenceConfig,
    negative_observation_likelihood,
    update_batch_gaussians_with_negative_evidence,
    update_single_gaussian_with_negative_evidence,
)
from evaluation.week2_benchmark import PreparedMatch, _load_match_periods
from evaluation.week4_benchmark import ContextPreparedMatch
from evaluation.week5_benchmark import (
    _build_est_cam_lookup,
    _collect_prior_records,
    _macro_aggregate,
    _paired_summary,
    evaluate_negative_evidence_on_match,
)
from loaders.common_schema import write_json
from visibility.camera import ProjectiveCamera
from visibility.camera_uncertainty import (
    CAMERA_NOISE_PRESETS,
    EstimatedCameraObservation,
    block_permute_estimated_cameras_for_control,
    camera_inclusion_probability,
    shift_estimated_cameras_for_control,
    simulate_estimated_camera_observations,
)
from visibility.visibility_sim import (
    DetectorDropoutConfig,
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
)


def _dense_2d_reference(
    mu: np.ndarray,
    cov: np.ndarray,
    est_cam: EstimatedCameraObservation,
    cfg: NegativeEvidenceConfig,
    y_eval: np.ndarray,
    *,
    grid_n: int = 101,
    half_sigma: float = 5.0,
) -> dict[str, Any]:
    """Brute-force dense 101x101 2D numerical integration reference over [-5, +5] prior std devs."""
    c = 0.5 * (cov + cov.T)
    L = np.linalg.cholesky(c)
    sdet = float(np.sqrt(np.linalg.det(c)))
    step = (2.0 * half_sigma) / grid_n
    g1 = np.linspace(-half_sigma + 0.5 * step, half_sigma - 0.5 * step, grid_n)
    gx, gy = np.meshgrid(g1, g1)
    gz = np.column_stack([gx.ravel(), gy.ravel()])  # (G, 2)
    pts = mu[None, :] + gz @ L.T
    w_prior = (np.exp(-0.5 * np.sum(gz * gz, axis=1)) / (2.0 * math.pi)) * (step * step)
    q = camera_inclusion_probability(pts, est_cam)
    like = negative_observation_likelihood(q, cfg)
    unnorm = w_prior * like
    Z_ref = float(np.sum(unnorm))
    w_post = unnorm / max(Z_ref, 1e-12)
    mu_ref = np.sum(w_post[:, None] * pts, axis=0)
    diff = pts - mu_ref[None, :]
    cov_ref = (diff.T * w_post[None, :]) @ diff

    # Exact reference NLL using Z_ref
    inv_c = np.linalg.inv(c)
    dy = y_eval - mu
    nll_prior = math.log(2.0 * math.pi) + 0.5 * math.log(float(np.linalg.det(c))) + 0.5 * float(dy @ inv_c @ dy)
    q_y = float(camera_inclusion_probability(y_eval.reshape(1, 2), est_cam)[0])
    like_y = float(negative_observation_likelihood(np.array([q_y]), cfg)[0])
    nll_ref = nll_prior - math.log(like_y) + math.log(max(Z_ref, 1e-12))
    return {"Z_t": Z_ref, "mean_xy": mu_ref, "cov_xy": cov_ref, "nll_nats": nll_ref}


def _audit2_numerical_convergence(j03_bundle: dict[str, Any], pdet: float = 0.92) -> dict[str, Any]:
    """Audit 2: 9x9 vs 13x13 vs 17x17 GH quadrature + 25x25 vs 41x41 vs 61x61 HDR convergence."""
    cam = ProjectiveCamera(aim_x_m=52.5, aim_y_m=34.0, hfov_deg=42.0)
    H = cam.homography_pitch_to_img()
    poly = cam.visible_ground_polygon(clip_to_pitch=False)
    est = EstimatedCameraObservation(
        frame_id=0, timestamp_s=0.0, preset_id="realistic_primary", est_aim_x_m=52.5, est_aim_y_m=34.0,
        est_hfov_deg=42.0, est_roll_deg=0.0, est_homography_pitch_to_img=H,
        est_unclipped_polygon_pitch=poly, boundary_sigma_u=0.09, boundary_sigma_v=0.09,
        is_exact_camera_oracle=False,
    )
    edge_pt, _ = cam.project_img_to_pitch(np.array([1.0, 0.0]))

    regimes = {
        "deep_inside_fov": (
            np.array([52.5, 34.0]),
            np.array([[4.0, 0.0], [0.0, 4.0]]),
            np.array([53.5, 34.5]),
        ),
        "near_camera_boundary": (
            edge_pt.copy(),
            np.array([[36.0, 0.0], [0.0, 25.0]]),
            edge_pt + np.array([4.0, 1.5]),
        ),
        "well_outside_fov": (
            np.array([5.0, 34.0]),
            np.array([[25.0, 0.0], [0.0, 25.0]]),
            np.array([8.0, 36.0]),
        ),
        "large_anisotropic_boundary": (
            edge_pt - np.array([2.0, 0.0]),
            np.array([[144.0, 54.0], [54.0, 36.0]]),  # ~4:1 rotated anisotropic covariance
            edge_pt + np.array([8.0, 4.0]),
        ),
    }

    synth_gh: dict[str, Any] = {}
    synth_hdr: dict[str, Any] = {}
    for rname, (mu, cov, y) in regimes.items():
        ref = _dense_2d_reference(mu, cov, est, NegativeEvidenceConfig(p_det=pdet), y, grid_n=101)
        by_ord = {}
        for order in (9, 13, 17):
            cfg = NegativeEvidenceConfig(p_det=pdet, quadrature_order=order, hdr_grid_n=25)
            out = update_single_gaussian_with_negative_evidence(mu, cov, est, cfg, y_eval=y, compute_hdr=False)
            by_ord[f"{order}x{order}"] = {
                "Z_t": round(float(out["Z_t"]), 6),
                "Z_abs_err_vs_101grid": round(abs(float(out["Z_t"]) - ref["Z_t"]), 6),
                "mean_err_m_vs_101grid": round(float(np.linalg.norm(out["mean_xy"] - ref["mean_xy"])), 5),
                "cov_frob_err_m2_vs_101grid": round(float(np.linalg.norm(out["cov_xy"] - ref["cov_xy"], ord="fro")), 5),
                "nll_nats": round(float(out["nll_exact_nats"]), 6),
                "nll_abs_err_vs_101grid": round(abs(float(out["nll_exact_nats"]) - ref["nll_nats"]), 6),
                "energy_score_m": round(float(out["energy_score_m"]), 6),
            }
        # Also record direct 9x9 vs 17x17 Energy Score difference
        by_ord["diff_9x9_vs_17x17"] = {
            "es_abs_diff_m": round(abs(by_ord["9x9"]["energy_score_m"] - by_ord["17x17"]["energy_score_m"]), 6),
            "nll_abs_diff_nats": round(abs(by_ord["9x9"]["nll_nats"] - by_ord["17x17"]["nll_nats"]), 6),
            "Z_abs_diff": round(abs(by_ord["9x9"]["Z_t"] - by_ord["17x17"]["Z_t"]), 6),
        }
        synth_gh[rname] = by_ord

        by_grid = {}
        for gn in (25, 41, 61):
            cfg_g = NegativeEvidenceConfig(p_det=pdet, quadrature_order=13, hdr_grid_n=gn)
            out_g = update_single_gaussian_with_negative_evidence(mu, cov, est, cfg_g, y_eval=y, compute_hdr=True)
            by_grid[f"{gn}x{gn}"] = {
                "hdr_cov": out_g["hdr_cov"],
                "hdr_area_m2": {k: round(float(v), 3) for k, v in out_g["hdr_area_m2"].items()},
            }
        synth_hdr[rname] = by_grid

    # Real-match convergence check on 1,000 stratified J03WMX records (across offscreen & in-FOV)
    recs = [
        r for r in j03_bundle["p_b5"]
        if (not r.abstained) and r.evidence_age_s is not None and r.evidence_age_s <= 10.0
    ]
    idx_sub = np.linspace(0, len(recs) - 1, min(1000, len(recs)), dtype=int)
    sub_recs = [recs[int(i)] for i in idx_sub]
    means = np.vstack([r.mean_xy for r in sub_recs])
    covs = np.stack([r.cov_xy for r in sub_recs], axis=0)
    ys = np.vstack([j03_bundle["gt_l"][(r.period, r.frame_id, r.entity_id)] for r in sub_recs])
    ecams = [j03_bundle["est_prim"][(r.period, r.frame_id)] for r in sub_recs]
    H_est = np.stack([c.est_homography_pitch_to_img for c in ecams], axis=0)
    su, sv = float(ecams[0].boundary_sigma_u), float(ecams[0].boundary_sigma_v)

    real_gh_outs = {}
    for order in (9, 13, 17):
        real_gh_outs[order] = update_batch_gaussians_with_negative_evidence(
            means_prior=means, covs_prior=covs, H_est_batch=H_est, sigma_u=su, sigma_v=sv,
            cfg=NegativeEvidenceConfig(p_det=pdet, quadrature_order=order, hdr_grid_n=25),
            ys_eval=ys, compute_hdr=False,
        )
    real_gh_summary = {}
    for cmp_ord in (9, 13):
        a = real_gh_outs[cmp_ord]
        b = real_gh_outs[17]
        m_diff = np.linalg.norm(a["mean_post"] - b["mean_post"], axis=1)
        z_diff = np.abs(a["Z_t"] - b["Z_t"])
        nll_diff = np.abs(a["nll_exact_nats"] - b["nll_exact_nats"])
        es_diff = np.abs(a["energy_score_m"] - b["energy_score_m"])
        cov_diff = np.linalg.norm(a["cov_post"] - b["cov_post"], axis=(1, 2))
        real_gh_summary[f"{cmp_ord}x{cmp_ord}_vs_17x17"] = {
            "n_records": len(sub_recs),
            "Z_mean_abs_diff": round(float(np.mean(z_diff)), 6),
            "Z_max_abs_diff": round(float(np.max(z_diff)), 6),
            "mean_pos_mean_diff_m": round(float(np.mean(m_diff)), 5),
            "mean_pos_p99_diff_m": round(float(np.percentile(m_diff, 99)), 5),
            "mean_pos_max_diff_m": round(float(np.max(m_diff)), 5),
            "cov_frob_mean_diff_m2": round(float(np.mean(cov_diff)), 5),
            "nll_mean_abs_diff_nats": round(float(np.mean(nll_diff)), 6),
            "nll_p99_abs_diff_nats": round(float(np.percentile(nll_diff, 99)), 6),
            "es_mean_abs_diff_m": round(float(np.mean(es_diff)), 6),
            "es_mean_signed_diff_m": round(float(np.mean(a["energy_score_m"] - b["energy_score_m"])), 6),
            "es_p99_abs_diff_m": round(float(np.percentile(es_diff, 99)), 6),
        }

    real_hdr_outs = {}
    for gn in (25, 41, 61):
        real_hdr_outs[gn] = update_batch_gaussians_with_negative_evidence(
            means_prior=means, covs_prior=covs, H_est_batch=H_est, sigma_u=su, sigma_v=sv,
            cfg=NegativeEvidenceConfig(p_det=pdet, quadrature_order=9, hdr_grid_n=gn),
            ys_eval=ys, compute_hdr=True,
        )
    real_hdr_summary = {}
    for gn in (25, 41, 61):
        o = real_hdr_outs[gn]
        real_hdr_summary[f"{gn}x{gn}"] = {
            "hdr_coverage": {lvl: round(float(np.mean(o["hdr_cov"][lvl])), 4) for lvl in ("50", "80", "90", "95")},
            "hdr_area_m2": {lvl: round(float(np.mean(o["hdr_area_m2"][lvl])), 2) for lvl in ("50", "80", "90", "95")},
        }
    real_hdr_summary["25x25_vs_61x61_90pct_membership_agreement"] = round(
        float(np.mean(real_hdr_outs[25]["hdr_cov"]["90"] == real_hdr_outs[61]["hdr_cov"]["90"])), 4
    )

    return {
        "synthetic_4_regimes_gh_vs_101grid": synth_gh,
        "synthetic_4_regimes_hdr_grids": synth_hdr,
        "real_j03wmx_1000_records_gh": real_gh_summary,
        "real_j03wmx_1000_records_hdr": real_hdr_summary,
    }


def main() -> None:
    t0 = time.perf_counter()
    norm_path = Path("data/external/normalized")
    cache_dir = norm_path / "cache_5hz"
    w2 = json.loads((norm_path / "week2_outputs/week2_benchmark_results.json").read_text(encoding="utf-8"))
    w4 = json.loads((norm_path / "week4_outputs/week4_benchmark_results.json").read_text(encoding="utf-8"))
    w5 = json.loads((norm_path / "week5_outputs/week5_benchmark_results.json").read_text(encoding="utf-8"))

    w2_cfg, w4_cfg, w5_cfg = w2["config"], w4["config"], w5["config"]
    inf_fps = float(w2_cfg["inference_fps"])
    policy_id = str(w2_cfg["primary_camera_policy"])
    seed = int(w2_cfg["seed"])
    drop_cfg = DetectorDropoutConfig(**w2_cfg["detector_dropout"])
    ball_drop_cfg = DetectorDropoutConfig(
        miss_rate=float(w4_cfg["ball_dropout"]["miss_rate"]),
        mean_burst_steps=float(w4_cfg["ball_dropout"]["mean_burst_steps"]),
        seed=seed + int(w4_cfg["ball_dropout"]["seed_offset"]),
    )
    locked_b2 = B2Config(**w2["metrica_zero_shot_consensus_params"]["B2_windowed_damped_cv"])
    cons_team = w4["metrica_zero_shot_consensus_params"][B5_TEAM_METHOD_ID]
    b5_all_cfg = B5Config(
        b2=locked_b2, use_team_context=True, use_ball_context=False,
        lambda_team=float(cons_team["lambda_team"]), pair_var_floor_m2=float(cons_team["pair_var_floor_m2"]),
        method_id="B5_all_history",
    )
    noise_primary = CAMERA_NOISE_PRESETS[str(w5_cfg["primary_camera_noise_preset"])]
    cam_seed_off = int(w5_cfg["camera_noise_seed_offset"])
    shuf_seed = int(w5_cfg["shuffled_camera_control_seed"])
    max_age = float(w5_cfg["max_offscreen_age_s"])
    eval_stride = int(w5_cfg["eval_stride"])

    dfl_ids = sorted(list(w2_cfg["fortuna_dusseldorf_matches"]) + list(w2_cfg["non_fortuna_dfl_matches"]))
    met_ids = list(w2_cfg["metrica_zero_shot_matches"])

    print("[W5.1] Loading 10 matches (B5_all_history prior + estimated cameras)...", flush=True)
    dfl_bundles: dict[str, dict[str, Any]] = {}
    met_bundles: dict[str, dict[str, Any]] = {}
    for ds, mids, target in (("dfl_idsse", dfl_ids, dfl_bundles), ("metrica", met_ids, met_bundles)):
        for mid in mids:
            ps = _load_match_periods(norm_path, ds, mid, inf_fps, cache_dir)
            cm = ContextPreparedMatch(PreparedMatch(ds, mid, ps, policy_id, drop_cfg, seed), ball_drop_cfg)
            p_b5, gt_l, cam_l = _collect_prior_records(cm, b5_all_cfg, eval_stride=eval_stride)
            est_prim = _build_est_cam_lookup(cm, noise_primary, seed_base=cam_seed_off)
            est_shuf = _build_est_cam_lookup(cm, noise_primary, seed_base=cam_seed_off, shuffled_seed=shuf_seed)
            # Build temporally smooth circular-shift (+60s = 300 steps) & block-permuted (30s = 150 steps) controls
            est_shift, est_block = {}, {}
            mid_hash = sum(ord(c) for c in mid)
            for pdata in cm.periods:
                ec_list = simulate_estimated_camera_observations(
                    cm.base.camera_states_by_period[pdata.period], noise_primary, seed=cam_seed_off + mid_hash + pdata.period * 97
                )
                for c in shift_estimated_cameras_for_control(ec_list, shift_steps=300):
                    est_shift[(pdata.period, c.frame_id)] = c
                for c in block_permute_estimated_cameras_for_control(ec_list, block_steps=150, seed=shuf_seed + 100 + mid_hash + pdata.period * 53):
                    est_block[(pdata.period, c.frame_id)] = c
            target[mid] = {
                "cm": cm, "p_b5": p_b5, "gt_l": gt_l, "cam_l": cam_l,
                "est_prim": est_prim, "est_shuf": est_shuf, "est_shift": est_shift, "est_block": est_block,
            }

    # ---- AUDIT 2: Numerical Convergence ----
    print(f"[W5.1] Audit 2: Running 9x9/13x13/17x17 GH & 25x25/41x41/61x61 HDR convergence ({time.perf_counter()-t0:.1f}s)...", flush=True)
    audit2 = _audit2_numerical_convergence(dfl_bundles["DFL-MAT-J03WMX"], pdet=0.92)

    # ---- AUDIT 1: Extended p_det Train-Only LOMO Analysis (0.50 -> 0.99) ----
    print(f"[W5.1] Audit 1: Running extended p_det sweep [0.50..0.99] across all 10 matches ({time.perf_counter()-t0:.1f}s)...", flush=True)
    ext_grid = [0.50, 0.70, 0.85, 0.90, 0.92, 0.95, 0.97, 0.985, 0.99]
    dfl_by_pdet: dict[float, list[dict[str, Any]]] = {pd: [] for pd in ext_grid}
    met_by_pdet: dict[float, list[dict[str, Any]]] = {pd: [] for pd in ext_grid}
    for pd in ext_grid:
        ncfg = NegativeEvidenceConfig(p_det=pd, strength=1.0, method_id=f"B5_neg_ev_pdet_{pd}")
        for m in dfl_ids:
            b = dfl_bundles[m]
            dfl_by_pdet[pd].append(
                evaluate_negative_evidence_on_match(b["p_b5"], b["gt_l"], b["cam_l"], b["est_prim"], ncfg, max_age_s=max_age, compute_hdr=False)
            )
        for m in met_ids:
            b = met_bundles[m]
            met_by_pdet[pd].append(
                evaluate_negative_evidence_on_match(b["p_b5"], b["gt_l"], b["cam_l"], b["est_prim"], ncfg, max_age_s=max_age, compute_hdr=False)
            )

    # Train-only LOMO selection per fold on extended grid (strictly 6 train matches, 0 Metrica tuning!)
    lomo_ext_selected_all_nll = {}
    lomo_ext_selected_all_es = {}
    for test_idx, test_mid in enumerate(dfl_ids):
        tr_idx = [i for i in range(len(dfl_ids)) if i != test_idx]
        best_nll = min(ext_grid, key=lambda pd: float(np.mean([dfl_by_pdet[pd][i]["all_unobserved_D0"]["nll_exact_nats"] for i in tr_idx])))
        best_es = min(ext_grid, key=lambda pd: float(np.mean([dfl_by_pdet[pd][i]["all_unobserved_D0"]["energy_score_m"] for i in tr_idx])))
        lomo_ext_selected_all_nll[test_mid] = best_nll
        lomo_ext_selected_all_es[test_mid] = best_es

    def _pack_pdet_curve(by_pd: dict[float, list[dict[str, Any]]]) -> dict[str, Any]:
        out = {}
        for pd in ext_grid:
            out[f"p_det={pd}"] = {
                VIS_CAMERA_EXCLUDED: _macro_aggregate(by_pd[pd], VIS_CAMERA_EXCLUDED),
                VIS_IN_FOV_DETECTOR_MISS: _macro_aggregate(by_pd[pd], VIS_IN_FOV_DETECTOR_MISS),
                "all_unobserved_D0": _macro_aggregate(by_pd[pd], "all_unobserved_D0"),
            }
        return out

    # Paired comparison of LOMO-selected extended p_det vs locked 0.92 on DFL & Metrica
    cons_ext_nll = float(max(set(lomo_ext_selected_all_nll.values()), key=list(lomo_ext_selected_all_nll.values()).count))
    dfl_ext_lomo_reps = [dfl_by_pdet[lomo_ext_selected_all_nll[m]][i] for i, m in enumerate(dfl_ids)]
    audit1 = {
        "extended_grid": ext_grid,
        "lomo_selected_pdet_by_all_D0_nll": lomo_ext_selected_all_nll,
        "lomo_selected_pdet_by_all_D0_es": lomo_ext_selected_all_es,
        "dfl_consensus_ext_pdet_nll": cons_ext_nll,
        "dfl_curve_by_pdet": _pack_pdet_curve(dfl_by_pdet),
        "metrica_zero_shot_curve_by_pdet": _pack_pdet_curve(met_by_pdet),
        "dfl_paired_ext_vs_0p92_offscreen": _paired_summary(dfl_ids, dfl_ext_lomo_reps, dfl_by_pdet[0.92], VIS_CAMERA_EXCLUDED),
        "dfl_paired_ext_vs_0p92_in_fov_miss": _paired_summary(dfl_ids, dfl_ext_lomo_reps, dfl_by_pdet[0.92], VIS_IN_FOV_DETECTOR_MISS),
        "metrica_paired_ext_vs_0p92_offscreen": _paired_summary(met_ids, met_by_pdet[cons_ext_nll], met_by_pdet[0.92], VIS_CAMERA_EXCLUDED),
        "metrica_paired_ext_vs_0p92_in_fov_miss": _paired_summary(met_ids, met_by_pdet[cons_ext_nll], met_by_pdet[0.92], VIS_IN_FOV_DETECTOR_MISS),
    }

    # ---- AUDIT 3: Temporally Smooth Camera Negative Controls (All 10 Matches, Locked p_det=0.92) ----
    print(f"[W5.1] Audit 3: Running smooth circular-shift & 30s block-permuted camera controls ({time.perf_counter()-t0:.1f}s)...", flush=True)
    ctrl_names = ["B5_all_history", "B5_neg_ev", "NC_shuffled_camera_neg_ev", "NC_circular_shift_camera_60s", "NC_block_permute_camera_30s"]
    dfl_ctrl: dict[str, list[dict[str, Any]]] = {k: [] for k in ctrl_names}
    met_ctrl: dict[str, list[dict[str, Any]]] = {k: [] for k in ctrl_names}

    for ds_mids, bundles, target in ((dfl_ids, dfl_bundles, dfl_ctrl), (met_ids, met_bundles, met_ctrl)):
        for m in ds_mids:
            b = bundles[m]
            target["B5_all_history"].append(
                evaluate_negative_evidence_on_match(b["p_b5"], b["gt_l"], b["cam_l"], b["est_prim"], NegativeEvidenceConfig(p_det=0.0, strength=0.0, method_id="B5_all_history"), max_age_s=max_age, compute_hdr=False)
            )
            target["B5_neg_ev"].append(dfl_by_pdet[0.92][dfl_ids.index(m)] if m in dfl_ids else met_by_pdet[0.92][met_ids.index(m)])
            target["NC_shuffled_camera_neg_ev"].append(
                evaluate_negative_evidence_on_match(b["p_b5"], b["gt_l"], b["cam_l"], b["est_shuf"], NegativeEvidenceConfig(p_det=0.92, strength=1.0, method_id="NC_shuffled_camera_neg_ev"), max_age_s=max_age, compute_hdr=False)
            )
            target["NC_circular_shift_camera_60s"].append(
                evaluate_negative_evidence_on_match(b["p_b5"], b["gt_l"], b["cam_l"], b["est_shift"], NegativeEvidenceConfig(p_det=0.92, strength=1.0, method_id="NC_circular_shift_camera_60s"), max_age_s=max_age, compute_hdr=False)
            )
            target["NC_block_permute_camera_30s"].append(
                evaluate_negative_evidence_on_match(b["p_b5"], b["gt_l"], b["cam_l"], b["est_block"], NegativeEvidenceConfig(p_det=0.92, strength=1.0, method_id="NC_block_permute_camera_30s"), max_age_s=max_age, compute_hdr=False)
            )

    audit3 = {
        "dfl_lomo": {
            k: {VIS_CAMERA_EXCLUDED: _macro_aggregate(dfl_ctrl[k], VIS_CAMERA_EXCLUDED), VIS_IN_FOV_DETECTOR_MISS: _macro_aggregate(dfl_ctrl[k], VIS_IN_FOV_DETECTOR_MISS)}
            for k in ctrl_names
        },
        "metrica_zero_shot": {
            k: {VIS_CAMERA_EXCLUDED: _macro_aggregate(met_ctrl[k], VIS_CAMERA_EXCLUDED), VIS_IN_FOV_DETECTOR_MISS: _macro_aggregate(met_ctrl[k], VIS_IN_FOV_DETECTOR_MISS)}
            for k in ctrl_names
        },
        "dfl_paired_b5_negev_vs_circ_shift_60s": _paired_summary(dfl_ids, dfl_ctrl["B5_neg_ev"], dfl_ctrl["NC_circular_shift_camera_60s"], VIS_CAMERA_EXCLUDED),
        "dfl_paired_b5_negev_vs_block_perm_30s": _paired_summary(dfl_ids, dfl_ctrl["B5_neg_ev"], dfl_ctrl["NC_block_permute_camera_30s"], VIS_CAMERA_EXCLUDED),
        "metrica_paired_b5_negev_vs_circ_shift_60s": _paired_summary(met_ids, met_ctrl["B5_neg_ev"], met_ctrl["NC_circular_shift_camera_60s"], VIS_CAMERA_EXCLUDED),
        "metrica_paired_b5_negev_vs_block_perm_30s": _paired_summary(met_ids, met_ctrl["B5_neg_ev"], met_ctrl["NC_block_permute_camera_30s"], VIS_CAMERA_EXCLUDED),
    }

    report = {
        "audit_id": "week5_1_scientific_closure_audit_v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "audit1_extended_pdet_tuning": audit1,
        "audit2_numerical_convergence": audit2,
        "audit3_smooth_camera_negative_controls": audit3,
    }
    out_file = norm_path / "week5_outputs/week5_1_closure_audit.json"
    write_json(out_file, report)
    print(f"[W5.1] Closure audit complete in {report['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
