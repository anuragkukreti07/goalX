"""Week 6 deterministic tests: fragmentation isolation, permutation invariance, causality,
1-to-1 global assignment, unknown-tracklet handling, ambiguity abstention, and uncertainty growth."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.negative_evidence import NegativeEvidenceConfig
from evaluation.data_loader import PeriodTrackingData
from identity.association import (
    AssociationConfig,
    DEFAULT_ASSOCIATION_CONFIGS,
    _compute_jpda_bipartite_marginals,
    _solve_r5_global_assignment,
    _williams_lau_bp_marginals,
    run_online_association_period,
)
from identity.dormant_state import OnlineIdentityStateManager
from identity.fragmentation import (
    AnonymousFrameObservation,
    FragmentedPeriodStream,
    TEAM_NOISE_PRESETS,
    build_level_a_fragmented_period,
)
from identity.metrics import evaluate_association_period
from identity.soccernet_level_b import extract_causal_crop_descriptor
from visibility.camera_uncertainty import (
    CAMERA_NOISE_PRESETS,
    simulate_estimated_camera_observations,
)
from visibility.policies import DEFAULT_CAMERA_POLICIES, simulate_camera_trajectory
from visibility.visibility_sim import VIS_CAMERA_EXCLUDED, VIS_VISIBLE_DETECTED


def _make_synthetic_period(n_frames: int = 80, seed: int = 123):
    """Build a small 4-player synthetic PeriodTrackingData with camera exits & simultaneous re-entries."""
    rng = np.random.default_rng(seed)
    fids = np.arange(n_frames, dtype=np.int64)
    ts = fids * 0.2
    n_ent = 4
    pos = np.zeros((n_frames, n_ent, 2), dtype=np.float64)
    # 4 well-separated players moving smoothly
    starts = np.array([[25.0, 20.0], [25.0, 48.0], [75.0, 22.0], [75.0, 46.0]])
    vels = np.array([[1.2, 0.3], [1.1, -0.2], [-1.0, 0.2], [-0.9, -0.3]])
    for i in range(n_ent):
        for t in range(n_frames):
            pos[t, i] = starts[i] + vels[i] * ts[t] + rng.normal(0.0, 0.05, size=2)

    gt_avail = np.ones((n_frames, n_ent), dtype=bool)
    obs_xy = pos.copy()
    cats = np.full((n_frames, n_ent), VIS_VISIBLE_DETECTED, dtype=object)

    # Gap 1: Players 0 & 1 disappear simultaneously during frames 20..30 (2.2s gap)
    obs_xy[20:31, 0:2, :] = np.nan
    cats[20:31, 0:2] = VIS_CAMERA_EXCLUDED
    # Gap 2: Player 2 disappears during frames 40..52 (2.6s gap)
    obs_xy[40:53, 2, :] = np.nan
    cats[40:53, 2] = VIS_CAMERA_EXCLUDED

    ball_xy = np.column_stack([np.linspace(30.0, 75.0, n_frames), np.full(n_frames, 34.0)])
    pdata = PeriodTrackingData(
        dataset="synthetic",
        match_id="SYN-W6",
        period=1,
        pitch_length_m=105.0,
        pitch_width_m=68.0,
        source_fps=25.0,
        inference_fps=5.0,
        ball_frame_ids_full=fids,
        ball_timestamps_full=ts,
        ball_xy_full=ball_xy,
        ball_observed_full=np.ones(n_frames, dtype=bool),
        sample_indices_in_full=fids,
        frame_ids=fids,
        timestamps_s=ts,
        entity_ids=["ENT_A", "ENT_B", "ENT_C", "ENT_D"],
        entity_types=["player", "player", "player", "goalkeeper"],
        team_ids=["HOME", "HOME", "AWAY", "AWAY"],
        roles=["", "", "", ""],
        positions_xy=pos,
        gt_available=gt_avail,
    )
    cams = simulate_camera_trajectory(fids, ts, ball_xy, np.ones(n_frames, dtype=bool), DEFAULT_CAMERA_POLICIES["medium_broadcast"], seed=42)
    est_cams = simulate_estimated_camera_observations(cams, CAMERA_NOISE_PRESETS["realistic_primary"], seed=5001)
    return pdata, obs_xy, cats, est_cams


def test_fragmentation_strips_persistent_ids_and_is_entity_permutation_invariant():
    """Stream must never expose persistent IDs; permuting entity columns yields identical R5 metrics."""
    pdata, obs_xy, cats, est_cams = _make_synthetic_period()
    stream1, truth1 = build_level_a_fragmented_period(pdata, obs_xy, cats, est_cams, seed=6001)

    # Confirm zero persistent IDs or evaluation attributes exist in stream
    for fr in stream1.frames:
        assert not hasattr(fr, "entity_ids")
        assert not hasattr(fr, "visibility_categories")
        assert fr.appearance_vecs is None
        for tid in fr.tracklet_ids:
            assert tid.startswith("TRK_")
            assert not any(eid in tid for eid in pdata.entity_ids)

    # Permute entity order and rename persistent IDs completely
    perm = [2, 0, 3, 1]
    pdata_p = PeriodTrackingData(
        dataset=pdata.dataset,
        match_id=pdata.match_id,
        period=pdata.period,
        pitch_length_m=pdata.pitch_length_m,
        pitch_width_m=pdata.pitch_width_m,
        source_fps=pdata.source_fps,
        inference_fps=pdata.inference_fps,
        ball_frame_ids_full=pdata.ball_frame_ids_full,
        ball_timestamps_full=pdata.ball_timestamps_full,
        ball_xy_full=pdata.ball_xy_full,
        ball_observed_full=pdata.ball_observed_full,
        sample_indices_in_full=pdata.sample_indices_in_full,
        frame_ids=pdata.frame_ids,
        timestamps_s=pdata.timestamps_s,
        entity_ids=[f"RENAMED_{k}" for k in perm],
        entity_types=[pdata.entity_types[k] for k in perm],
        team_ids=[pdata.team_ids[k] for k in perm],
        roles=[pdata.roles[k] for k in perm],
        positions_xy=pdata.positions_xy[:, perm, :],
        gt_available=pdata.gt_available[:, perm],
    )
    stream2, truth2 = build_level_a_fragmented_period(
        pdata_p, obs_xy[:, perm, :], cats[:, perm], est_cams, seed=6009
    )

    cfg = DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"]
    out1 = run_online_association_period(stream1, cfg)
    out2 = run_online_association_period(stream2, cfg)
    m1 = evaluate_association_period(out1, truth1)
    m2 = evaluate_association_period(out2, truth2)

    assert m1["counts"]["reentries"] == m2["counts"]["reentries"] == 3
    assert m1["association"]["correct_reentry_rate"] == pytest.approx(m2["association"]["correct_reentry_rate"], abs=1e-9)
    assert m1["association"]["correct_reentry_rate"] == pytest.approx(1.0, abs=1e-9)
    assert m1["association"]["f1"] == pytest.approx(m2["association"]["f1"], abs=1e-9)
    assert out1.duplicate_assignments_same_frame == 0
    assert out2.duplicate_assignments_same_frame == 0


def test_strict_causality_mutating_future_frames_never_changes_past_decisions():
    """Mutating stream observations strictly after t_cut must leave all decisions <= t_cut bit-for-bit identical."""
    pdata, obs_xy, cats, est_cams = _make_synthetic_period()
    stream_a, _ = build_level_a_fragmented_period(pdata, obs_xy, cats, est_cams, seed=6001)

    t_cut = 35
    # Deep-copy stream and drastically corrupt everything after t_cut
    frames_b = []
    for fr in stream_a.frames:
        if fr.frame_index <= t_cut:
            frames_b.append(fr)
        else:
            frames_b.append(
                AnonymousFrameObservation(
                    frame_index=fr.frame_index,
                    frame_id=fr.frame_id,
                    timestamp_s=fr.timestamp_s,
                    tracklet_ids=fr.tracklet_ids,
                    positions_xy=fr.positions_xy + np.array([[25.0, -18.0]]),
                    noisy_team_ids=tuple(None for _ in fr.noisy_team_ids),
                    appearance_vecs=None,
                    est_camera=fr.est_camera,
                )
            )
    stream_b = FragmentedPeriodStream(
        evidence_level=stream_a.evidence_level,
        dataset=stream_a.dataset,
        match_id=stream_a.match_id,
        period=stream_a.period,
        pitch_length_m=stream_a.pitch_length_m,
        pitch_width_m=stream_a.pitch_width_m,
        fps=stream_a.fps,
        known_team_vocab=stream_a.known_team_vocab,
        team_noise_label=stream_a.team_noise_label,
        frames=frames_b,
    )

    for mode_key in ("R1_nearest_position", "R3_team_context_aware", "R4_probabilistic_unknown", "R5_global_bipartite"):
        cfg = DEFAULT_ASSOCIATION_CONFIGS[mode_key]
        out_a = run_online_association_period(stream_a, cfg)
        out_b = run_online_association_period(stream_b, cfg)
        dec_a = [d for d in out_a.decisions if d.frame_index <= t_cut]
        dec_b = [d for d in out_b.decisions if d.frame_index <= t_cut]
        assert len(dec_a) == len(dec_b)
        for da, db in zip(dec_a, dec_b):
            assert da.tracklet_id == db.tracklet_id
            assert da.decision == db.decision
            assert da.assigned_identity_id == db.assigned_identity_id
            assert da.matched_parent_tracklet_id == db.matched_parent_tracklet_id
            assert da.assigned_prob == pytest.approx(db.assigned_prob, abs=1e-12)
            assert da.unknown_prob == pytest.approx(db.unknown_prob, abs=1e-12)


def test_r5_global_bipartite_prevents_duplicates_and_explains_away():
    """Two simultaneous same-team re-entries: R5 solves 1-to-1 global matching with zero duplicates."""
    # Player A at (30, 30), Player B at (36, 30) stationary -> disappear 2s -> reappear at (35, 30) and (40, 30)!
    # Notice: (35, 30) is closer to B (1m vs 5m), AND (40, 30) is ALSO closer to B (4m vs 10m)!
    # Independent R4 would want to assign BOTH to B, causing a duplicate collision,
    # whereas global R5 jointly matches A->(35,30) and B->(40,30) (sum d^2 = 25+16=41 vs A->40,B->35 = 100+1=101)!
    frames: list[AnonymousFrameObservation] = []
    for t in range(10):
        frames.append(
            AnonymousFrameObservation(
                frame_index=t, frame_id=t, timestamp_s=t * 0.2,
                tracklet_ids=("TRK_A1", "TRK_B1"),
                positions_xy=np.array([[30.0, 30.0], [36.0, 30.0]]),
                noisy_team_ids=("T0", "T0"), appearance_vecs=None, est_camera=None,
            )
        )
    # Disappear for 2.0s (frames 10..19)
    for t in range(10, 20):
        frames.append(
            AnonymousFrameObservation(
                frame_index=t, frame_id=t, timestamp_s=t * 0.2,
                tracklet_ids=(), positions_xy=np.zeros((0, 2)),
                noisy_team_ids=(), appearance_vecs=None, est_camera=None,
            )
        )
    # Simultaneous re-entry at frame 20
    frames.append(
        AnonymousFrameObservation(
            frame_index=20, frame_id=20, timestamp_s=4.0,
            tracklet_ids=("TRK_NEW1", "TRK_NEW2"),
            positions_xy=np.array([[35.0, 30.0], [40.0, 30.0]]),
            noisy_team_ids=("T0", "T0"), appearance_vecs=None, est_camera=None,
        )
    )
    stream = FragmentedPeriodStream(
        evidence_level="level_a_synthetic_fragmentation",
        dataset="syn", match_id="SYN-BIP", period=1, pitch_length_m=105.0, pitch_width_m=68.0,
        fps=5.0, known_team_vocab=("T0", "T1"), team_noise_label="clean_team", frames=frames,
    )
    cfg_r5 = AssociationConfig(method_id="R5", mode="R5", spatial_prior="b2", use_team_cue=True, tau_accept=0.55)
    out_r5 = run_online_association_period(stream, cfg_r5)
    assert out_r5.duplicate_assignments_same_frame == 0
    dec_re = {d.tracklet_id: d for d in out_r5.decisions if d.frame_index == 20}
    assert dec_re["TRK_NEW1"].matched_parent_tracklet_id == "TRK_A1"
    assert dec_re["TRK_NEW2"].matched_parent_tracklet_id == "TRK_B1"
    assert dec_re["TRK_NEW1"].assigned_identity_id != dec_re["TRK_NEW2"].assigned_identity_id


def test_unknown_tracklet_and_ambiguous_symmetry_abstention():
    """Far unmatched player yields I_unknown; symmetric 50/50 crossing forces honest abstention."""
    frames: list[AnonymousFrameObservation] = []
    # Two same-team dormant players at (40, 30) and (40, 38)
    for t in range(10):
        frames.append(
            AnonymousFrameObservation(
                frame_index=t, frame_id=t, timestamp_s=t * 0.2,
                tracklet_ids=("TRK_P1", "TRK_P2"),
                positions_xy=np.array([[40.0, 30.0], [40.0, 38.0]]),
                noisy_team_ids=("T0", "T0"), appearance_vecs=None, est_camera=None,
            )
        )
    for t in range(10, 25):
        frames.append(
            AnonymousFrameObservation(
                frame_index=t, frame_id=t, timestamp_s=t * 0.2,
                tracklet_ids=(), positions_xy=np.zeros((0, 2)),
                noisy_team_ids=(), appearance_vecs=None, est_camera=None,
            )
        )
    # Frame 25: (a) completely new player far away at (95, 60) -> I_unknown!
    #           (b) single ambiguous re-entry right at exact midpoint (40, 34) -> 50/50 -> abstain!
    frames.append(
        AnonymousFrameObservation(
            frame_index=25, frame_id=25, timestamp_s=5.0,
            tracklet_ids=("TRK_FAR_NEW", "TRK_MID_AMBIG"),
            positions_xy=np.array([[95.0, 60.0], [40.0, 34.0]]),
            noisy_team_ids=("T1", "T0"), appearance_vecs=None, est_camera=None,
        )
    )
    stream = FragmentedPeriodStream(
        evidence_level="level_a_synthetic_fragmentation",
        dataset="syn", match_id="SYN-UNK", period=1, pitch_length_m=105.0, pitch_width_m=68.0,
        fps=5.0, known_team_vocab=("T0", "T1"), team_noise_label="clean_team", frames=frames,
    )
    cfg = DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"]
    out = run_online_association_period(stream, cfg)
    dec = {d.tracklet_id: d for d in out.decisions if d.frame_index == 25}

    # Far new player must strongly prefer I_unknown
    assert dec["TRK_FAR_NEW"].decision == "abstained_unknown"
    assert dec["TRK_FAR_NEW"].unknown_prob > 0.90
    assert dec["TRK_FAR_NEW"].matched_dormant_identity_id is None

    # Exact midpoint between symmetric same-team players => ~50/50 => must abstain cleanly!
    assert dec["TRK_MID_AMBIG"].decision == "abstained_unknown"
    assert dec["TRK_MID_AMBIG"].best_candidate_prob == pytest.approx(0.5, abs=0.05)
    assert dec["TRK_MID_AMBIG"].matched_dormant_identity_id is None


def test_dormant_uncertainty_grows_monotonically_with_age():
    """Dormant identity covariance trace must strictly increase with evidence age (never artificially certain)."""
    mgr = OnlineIdentityStateManager(team_vocab=("T0", "T1"))
    hyp = mgr.create_identity(
        tracklet_id="TRK_1", frame_id=0, timestamp_s=0.0,
        xy=np.array([50.0, 34.0]), obs_team="T0", appearance_vec=None,
    )
    mgr.mark_missing_dormant(set(), 0.2)
    traces = []
    for age in (1.0, 3.0, 6.0, 10.0, 20.0):
        pred = mgr.predict_dormant_batch(
            dormant_ids=[hyp.identity_id], timestamp_s=age, active_ids=[],
            est_camera=None, use_b5=False, use_neg_ev=False,
        )[hyp.identity_id]
        traces.append(float(np.trace(pred.b2_cov_xy)))
    for a, b in zip(traces[:-1], traces[1:]):
        assert b > a + 1.0


def test_causal_appearance_descriptor_distinguishes_kits_without_future_leakage():
    """Causal single-frame HSV/Lab crop descriptor separates jersey colors and never uses future frames."""
    # Synthesize two 120x60 BGR images: red jersey vs blue jersey
    img_red = np.zeros((120, 60, 3), dtype=np.uint8)
    img_red[15:65, 10:50] = (20, 25, 220)   # BGR red torso
    img_red[65:105, 12:48] = (240, 240, 240)  # white shorts
    img_blue = np.zeros((120, 60, 3), dtype=np.uint8)
    img_blue[15:65, 10:50] = (220, 30, 20)  # BGR blue torso
    img_blue[65:105, 12:48] = (25, 25, 25)  # black shorts

    bbox = {"x": 0, "y": 0, "w": 60, "h": 120}
    f_red = extract_causal_crop_descriptor(img_red, bbox)
    f_blue = extract_causal_crop_descriptor(img_blue, bbox)
    assert f_red is not None and f_blue is not None
    assert f_red.shape == (57,) and f_blue.shape == (57,)
    assert np.linalg.norm(f_red) == pytest.approx(1.0, abs=1e-6)
    assert float(np.dot(f_red, f_red)) == pytest.approx(1.0, abs=1e-6)
    assert float(np.dot(f_red, f_blue)) < 0.70

    # Symmetric spatial ambiguity disambiguated causally by real appearance, invariant to future appearance mutation!
    def _make_app_stream(corrupt_future: bool) -> FragmentedPeriodStream:
        frames = []
        for t in range(6):
            frames.append(
                AnonymousFrameObservation(
                    frame_index=t, frame_id=t, timestamp_s=t * 0.2,
                    tracklet_ids=("TRK_R", "TRK_B"),
                    positions_xy=np.array([[40.0, 30.0], [40.0, 38.0]]),
                    noisy_team_ids=(None, None),
                    appearance_vecs=np.vstack([f_red, f_blue]),
                    est_camera=None,
                )
            )
        for t in range(6, 16):
            frames.append(
                AnonymousFrameObservation(
                    frame_index=t, frame_id=t, timestamp_s=t * 0.2,
                    tracklet_ids=(), positions_xy=np.zeros((0, 2)),
                    noisy_team_ids=(), appearance_vecs=None, est_camera=None,
                )
            )
        # Re-entry at exact spatial midpoint (40, 34) with RED appearance -> must match TRK_R!
        frames.append(
            AnonymousFrameObservation(
                frame_index=16, frame_id=16, timestamp_s=3.2,
                tracklet_ids=("TRK_RE",),
                positions_xy=np.array([[40.0, 34.0]]),
                noisy_team_ids=(None,),
                appearance_vecs=f_red[None, :],
                est_camera=None,
            )
        )
        # Future frame 17: flip appearance completely to blue when corrupt_future=True
        frames.append(
            AnonymousFrameObservation(
                frame_index=17, frame_id=17, timestamp_s=3.4,
                tracklet_ids=("TRK_RE",),
                positions_xy=np.array([[40.5, 34.0]]),
                noisy_team_ids=(None,),
                appearance_vecs=(f_blue if corrupt_future else f_red)[None, :],
                est_camera=None,
            )
        )
        return FragmentedPeriodStream(
            evidence_level="level_b_real_broadcast",
            dataset="syn", match_id="SYN-APP", period=1, pitch_length_m=105.0, pitch_width_m=68.0,
            fps=5.0, known_team_vocab=(), team_noise_label="no_team_visual_only", frames=frames,
        )

    cfg_app = AssociationConfig(
        method_id="R5_app", mode="R5", spatial_prior="b2", use_team_cue=False,
        use_appearance_cue=True, appearance_beta=8.0, tau_accept=0.65,
    )
    out_clean = run_online_association_period(_make_app_stream(False), cfg_app)
    out_mut = run_online_association_period(_make_app_stream(True), cfg_app)
    d_clean = [d for d in out_clean.decisions if d.tracklet_id == "TRK_RE"][0]
    d_mut = [d for d in out_mut.decisions if d.tracklet_id == "TRK_RE"][0]
    assert d_clean.decision == "associated"
    assert d_clean.matched_parent_tracklet_id == "TRK_R"
    assert d_clean.assigned_prob == pytest.approx(d_mut.assigned_prob, abs=1e-12)
    assert d_clean.matched_parent_tracklet_id == d_mut.matched_parent_tracklet_id


def test_false_reentry_cannot_inflate_recall():
    """Recall must equal correct_reentry / total_reentries (false links must NOT shrink recall denominator)."""
    # 2 players swap positions while offscreen so R1 nearest-position makes 2 FALSE links (0 correct, 0 missed)
    frames = []
    for t in range(5):
        frames.append(
            AnonymousFrameObservation(
                frame_index=t, frame_id=t, timestamp_s=t * 0.2,
                tracklet_ids=("TRK_A1", "TRK_B1"),
                positions_xy=np.array([[30.0, 30.0], [34.0, 30.0]]),
                noisy_team_ids=("T0", "T0"), appearance_vecs=None, est_camera=None,
            )
        )
    for t in range(5, 10):
        frames.append(
            AnonymousFrameObservation(
                frame_index=t, frame_id=t, timestamp_s=t * 0.2,
                tracklet_ids=(), positions_xy=np.zeros((0, 2)),
                noisy_team_ids=(), appearance_vecs=None, est_camera=None,
            )
        )
    # Reappear swapped: true A is at (34, 30), true B is at (30, 30)
    frames.append(
        AnonymousFrameObservation(
            frame_index=10, frame_id=10, timestamp_s=2.0,
            tracklet_ids=("TRK_A2", "TRK_B2"),
            positions_xy=np.array([[34.0, 30.0], [30.0, 30.0]]),
            noisy_team_ids=("T0", "T0"), appearance_vecs=None, est_camera=None,
        )
    )
    stream = FragmentedPeriodStream(
        evidence_level="level_a_synthetic_fragmentation",
        dataset="syn", match_id="SYN-REC", period=1, pitch_length_m=105.0, pitch_width_m=68.0,
        fps=5.0, known_team_vocab=("T0", "T1"), team_noise_label="clean_team", frames=frames,
    )
    from identity.fragmentation import FragmentationGroundTruth, TrackletBirthTruth
    truths = {
        "TRK_A1": TrackletBirthTruth("TRK_A1", 0, 0, 0.0, 4, 0.8, 5, "E_A", "T0", "player", True, None, None, "initial_birth", "initial_birth", None, (30.0, 30.0), None, 0, 0, 4.0, False),
        "TRK_B1": TrackletBirthTruth("TRK_B1", 0, 0, 0.0, 4, 0.8, 5, "E_B", "T0", "player", True, None, None, "initial_birth", "initial_birth", None, (34.0, 30.0), None, 0, 0, 4.0, False),
        "TRK_A2": TrackletBirthTruth("TRK_A2", 10, 10, 2.0, 10, 2.0, 1, "E_A", "T0", "player", False, "TRK_A1", 1.2, "(0.5,2]s", "camera_excluded_offscreen", 4.0, (34.0, 30.0), (30.0, 30.0), 2, 2, 4.0, False),
        "TRK_B2": TrackletBirthTruth("TRK_B2", 10, 10, 2.0, 10, 2.0, 1, "E_B", "T0", "player", False, "TRK_B1", 1.2, "(0.5,2]s", "camera_excluded_offscreen", 4.0, (30.0, 30.0), (34.0, 30.0), 2, 2, 4.0, False),
    }
    truth = FragmentationGroundTruth("syn", "SYN-REC", 1, {"TRK_A1": "E_A", "TRK_B1": "E_B", "TRK_A2": "E_A", "TRK_B2": "E_B"}, truths, ["TRK_A1", "TRK_B1", "TRK_A2", "TRK_B2"])
    out = run_online_association_period(stream, DEFAULT_ASSOCIATION_CONFIGS["R1_nearest_position"])
    res = evaluate_association_period(out, truth)
    assert res["counts"]["reentries"] == 2
    assert res["counts"]["false_reentry"] == 2
    assert res["association"]["recall"] == 0.0
    assert res["association"]["precision"] == 0.0
    assert res["association"]["f1"] == 0.0


def test_reentry_temporal_alignment_no_double_counting_and_no_future_camera():
    """Audit 1: t_prev camera filter -> 1-step motion propagation must not double-count B2 variance or peek at camera[t]."""
    cams_fids = np.arange(15, dtype=np.int64)
    ts = cams_fids * 0.2
    ball_xy = np.column_stack([np.linspace(40.0, 55.0, 15), np.full(15, 34.0)])
    true_cams = simulate_camera_trajectory(
        cams_fids, ts, ball_xy, np.ones(15, dtype=bool), DEFAULT_CAMERA_POLICIES["medium_broadcast"], seed=42
    )
    est_cams = simulate_estimated_camera_observations(true_cams, CAMERA_NOISE_PRESETS["realistic_primary"], seed=5001)

    # 1. Zero-negative-evidence identity check: predict_dormant_for_reentry(strength=0, use_b5=False) == B2(t) bit-for-bit!
    mgr0 = OnlineIdentityStateManager(
        team_vocab=("T0", "T1"),
        negev_cfg=NegativeEvidenceConfig(p_det=0.92, strength=0.0),
    )
    h0 = mgr0.create_identity(tracklet_id="TRK_1", frame_id=0, timestamp_s=0.0, xy=np.array([45.0, 34.0]), obs_team="T0", appearance_vec=None)
    for k in range(1, 5):
        h0.observe(
            tracklet_id="TRK_1", frame_id=k, timestamp_s=k * 0.2,
            xy=np.array([45.0 + 0.6 * k, 34.0 - 0.1 * k]), obs_team="T0",
            team_vocab=("T0", "T1"), assumed_team_flip_prob=0.05, appearance_vec=None, b2_cfg=mgr0.b2_cfg,
        )
    mgr0.mark_missing_dormant(set(), 1.0)
    # Consecutive missing observations from t=1.0..1.8 (t_prev=1.8), re-entry at t=2.0
    pred_re = mgr0.predict_dormant_for_reentry(
        dormant_ids=[h0.identity_id], reentry_timestamp_s=2.0, active_ids_now=[],
        prev_timestamp_s=1.8, prev_active_ids=[], prev_active_xy={}, prev_est_camera=est_cams[9],
        use_b5=False, use_neg_ev=True,
    )[h0.identity_id]
    # Zero double-counting: negev_mean & negev_cov with strength=0 MUST match B2(2.0) to 1e-12!
    np.testing.assert_allclose(pred_re.negev_mean_xy, pred_re.b2_mean_xy, atol=1e-12)
    np.testing.assert_allclose(pred_re.negev_cov_xy, pred_re.b2_cov_xy, atol=1e-12)

    # 2. Active negative evidence at camera boundary: must depend ONLY on prev_est_camera (t_prev), NEVER camera[t]!
    # Build two streams identical up to t=9, with est_camera[10] (re-entry frame) wildly mutated in stream B!
    frames_a, frames_b = [], []
    for k in range(5):
        fr = AnonymousFrameObservation(
            frame_index=k, frame_id=k, timestamp_s=k * 0.2, tracklet_ids=("TRK_INIT",),
            positions_xy=np.array([[62.0 + 0.4 * k, 34.0]]), noisy_team_ids=("T0",),
            appearance_vecs=None, est_camera=est_cams[k],
        )
        frames_a.append(fr)
        frames_b.append(fr)
    for k in range(5, 10):
        fr = AnonymousFrameObservation(
            frame_index=k, frame_id=k, timestamp_s=k * 0.2, tracklet_ids=(),
            positions_xy=np.zeros((0, 2)), noisy_team_ids=(), appearance_vecs=None, est_camera=est_cams[k],
        )
        frames_a.append(fr)
        frames_b.append(fr)
    # Re-entry at frame 10 near right camera edge: stream B replaces est_camera[10] with est_camera[0]!
    frames_a.append(AnonymousFrameObservation(10, 10, 2.0, ("TRK_RE",), np.array([[66.0, 34.0]]), ("T0",), None, est_cams[10]))
    frames_b.append(AnonymousFrameObservation(10, 10, 2.0, ("TRK_RE",), np.array([[66.0, 34.0]]), ("T0",), None, est_cams[0]))

    sa = FragmentedPeriodStream("level_a_synthetic_fragmentation", "syn", "SYN-ALN", 1, 105.0, 68.0, 5.0, ("T0", "T1"), "clean_team", frames_a)
    sb = FragmentedPeriodStream("level_a_synthetic_fragmentation", "syn", "SYN-ALN", 1, 105.0, 68.0, 5.0, ("T0", "T1"), "clean_team", frames_b)
    cfg = DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"]
    oa = run_online_association_period(sa, cfg)
    ob = run_online_association_period(sb, cfg)
    da = [d for d in oa.decisions if d.tracklet_id == "TRK_RE"][0]
    db = [d for d in ob.decisions if d.tracklet_id == "TRK_RE"][0]
    assert da.assigned_prob == pytest.approx(db.assigned_prob, abs=1e-12)
    assert da.unknown_prob == pytest.approx(db.unknown_prob, abs=1e-12)


def test_confidence_scoring_accounts_for_true_identity_ranked_below_fifth():
    """Audit 2: When true dormant identity ranks 7th (> 5th), full-distribution NLL and Brier must use exact p_true."""
    from identity.fragmentation import FragmentationGroundTruth, TrackletBirthTruth

    # 8 dormant same-team players spaced progressively farther from re-entry target (50, 34)
    # Place true entity E_6 at 7th closest position so it ranks #7!
    xs = [50.2, 50.8, 51.5, 52.3, 53.2, 54.2, 55.3, 58.0]
    frames = []
    for t in range(4):
        frames.append(
            AnonymousFrameObservation(
                frame_index=t, frame_id=t, timestamp_s=t * 0.2,
                tracklet_ids=tuple(f"TRK_D{i}" for i in range(8)),
                positions_xy=np.column_stack([xs, np.full(8, 34.0)]),
                noisy_team_ids=("T0",) * 8, appearance_vecs=None, est_camera=None,
            )
        )
    for t in range(4, 14):
        frames.append(AnonymousFrameObservation(t, t, t * 0.2, (), np.zeros((0, 2)), (), None, None))
    # Re-entry at (50.0, 34.0) belonging to E_6 (the 7th closest dormant candidate!)
    frames.append(AnonymousFrameObservation(14, 14, 2.8, ("TRK_RE6",), np.array([[50.0, 34.0]]), ("T0",), None, None))

    stream = FragmentedPeriodStream("level_a_synthetic_fragmentation", "syn", "SYN-GT5", 1, 105.0, 68.0, 5.0, ("T0", "T1"), "clean_team", frames)
    cfg = AssociationConfig(method_id="R5", mode="R5", spatial_prior="b2", use_team_cue=True, unknown_log_prior=-2.0, tau_accept=0.5)
    out = run_online_association_period(stream, cfg)

    dec_re = [d for d in out.decisions if d.tracklet_id == "TRK_RE6"][0]
    assert len(dec_re.all_candidate_probs) == 8
    assert dec_re.unknown_prob + sum(p for _, _, p in dec_re.all_candidate_probs) == pytest.approx(1.0, abs=1e-10)

    # Extract true candidate probability directly from all_candidate_probs (rank 7!)
    rank_and_p = [(rk, p) for rk, (_, trk, p) in enumerate(dec_re.all_candidate_probs, start=1) if trk == "TRK_D6"]
    assert len(rank_and_p) == 1
    rk_true, p_true = rank_and_p[0]
    assert rk_true == 7
    assert p_true > 1e-4  # non-trivial tail mass outside top-5!

    # Build ground truth assigning TRK_RE6 -> E_6
    truths = {}
    t2e = {}
    for i in range(8):
        tid = f"TRK_D{i}"
        t2e[tid] = f"E_{i}"
        truths[tid] = TrackletBirthTruth(tid, 0, 0, 0.0, 3, 0.6, 4, f"E_{i}", "T0", "player", True, None, None, "initial_birth", "initial_birth", None, (xs[i], 34.0), None, 0, 0, 1.0, False)
    t2e["TRK_RE6"] = "E_6"
    truths["TRK_RE6"] = TrackletBirthTruth("TRK_RE6", 14, 14, 2.8, 14, 2.8, 1, "E_6", "T0", "player", False, "TRK_D6", 2.2, "(2,5]s", "camera_excluded_offscreen", 5.3, (50.0, 34.0), (xs[6], 34.0), 1, 1, 1.0, False)
    truth = FragmentationGroundTruth("syn", "SYN-GT5", 1, t2e, truths, list(truths.keys()))

    res = evaluate_association_period(out, truth)
    assert res["confidence"]["n_true_ranked_gt5"] == 1
    assert res["association"]["top5_recall"] == 0.0
    assert res["confidence"]["max_prob_sum_err"] < 1e-7
    # Verify exact full-distribution NLL & Brier (no silent 1e-6 top-5 truncation cliff!)
    expected_nll = -np.log(p_true)
    expected_brier = 1.0 - 2.0 * p_true + dec_re.unknown_prob ** 2 + sum(p ** 2 for _, _, p in dec_re.all_candidate_probs)
    assert res["confidence"]["assoc_nll_nats"] == pytest.approx(expected_nll, abs=5e-4)
    assert res["confidence"]["brier_score"] == pytest.approx(expected_brier, abs=5e-4)


def test_r5_bipartite_marginals_satisfy_row_and_column_constraints_and_match_exact():
    """Audit 3: Williams-Lau BP must satisfy row_sum==1 and col_sum<=1 on large components & closely match exact enum."""
    rng = np.random.default_rng(6103)

    # 1a. Sparse realistic 4x4 component (2 competing candidates per tracklet): BP closely matches exact
    ll_sparse = np.full((4, 4), -25.0)
    for r in range(4):
        ll_sparse[r, r] = -3.0
        ll_sparse[r, (r + 1) % 4] = -4.2
    unk_sparse = np.full(4, -7.0)
    m_ex_s, _, d_ex_s = _compute_jpda_bipartite_marginals(ll_sparse, unk_sparse, exact_max_k=6, return_diagnostics=True)
    m_bp_s, u_bp_s = _williams_lau_bp_marginals(ll_sparse, unk_sparse, n_iters=80)
    assert d_ex_s["max_row_sum_err"] < 1e-10
    assert d_ex_s["max_col_cap_violation"] < 1e-10
    assert float(np.max(np.abs(m_bp_s - m_ex_s))) < 0.04

    # 1b. Dense complete 4x4 competing component: BP preserves exact constraints & MAP argmax
    ll_small = rng.normal(-4.0, 2.2, size=(4, 4))
    unk_small = np.full(4, -7.0)
    m_ex, u_ex, d_ex = _compute_jpda_bipartite_marginals(
        ll_small, unk_small, exact_max_k=6, return_diagnostics=True
    )
    m_bp, u_bp = _williams_lau_bp_marginals(ll_small, unk_small, n_iters=80)
    assert d_ex["max_row_sum_err"] < 1e-10
    assert d_ex["max_col_cap_violation"] < 1e-10
    assert np.max(np.abs((np.sum(m_bp, axis=1) + u_bp) - 1.0)) < 1e-10
    assert np.max(np.maximum(0.0, np.sum(m_bp, axis=0) - 1.0)) < 1e-9
    assert np.array_equal(np.argmax(m_bp, axis=1), np.argmax(m_ex, axis=1))
    assert float(np.mean(np.abs(m_bp - m_ex))) < 0.08

    # 2. Large strongly competing 10x7 component (forces BP path Kc=10 > exact_max_k=6)
    ll_big = rng.normal(-2.0, 1.5, size=(10, 7))
    unk_big = np.full(10, -8.5)  # strong competition for only 7 dormant slots!
    m_big, u_big, d_big = _compute_jpda_bipartite_marginals(
        ll_big, unk_big, exact_max_k=6, max_edges_per_row=10, bp_iters=80, return_diagnostics=True
    )
    assert d_big["n_bp_approx"] == 1
    assert d_big["max_row_sum_err"] < 1e-9
    assert d_big["max_col_cap_violation"] < 1e-9
    assert np.all(m_big >= 0.0) and np.all(u_big >= 0.0)


def test_controlled_metamorphic_permutation_invariance_many_entities():
    """Audit 5: Permuting 12 persistent source entities while preserving identical observations & anonymous ordering yields bit-for-bit identical decisions."""
    rng = np.random.default_rng(6105)
    n_frames, n_ent = 70, 12
    fids = np.arange(n_frames, dtype=np.int64)
    ts = fids * 0.2
    pos = np.zeros((n_frames, n_ent, 2), dtype=np.float64)
    starts = np.column_stack([rng.uniform(15.0, 90.0, n_ent), rng.uniform(8.0, 60.0, n_ent)])
    vels = rng.uniform(-1.5, 1.5, size=(n_ent, 2))
    for i in range(n_ent):
        for t in range(n_frames):
            pos[t, i] = starts[i] + vels[i] * ts[t] + rng.normal(0.0, 0.05, size=2)

    obs_xy = pos.copy()
    cats = np.full((n_frames, n_ent), VIS_VISIBLE_DETECTED, dtype=object)
    # Simultaneous multi-player gaps (K=3 at frames 15..25, K=4 at frames 38..50)
    obs_xy[15:26, [0, 3, 7], :] = np.nan
    cats[15:26, [0, 3, 7]] = VIS_CAMERA_EXCLUDED
    obs_xy[38:51, [1, 4, 8, 10], :] = np.nan
    cats[38:51, [1, 4, 8, 10]] = VIS_CAMERA_EXCLUDED

    ball_xy = np.column_stack([np.linspace(30.0, 75.0, n_frames), np.full(n_frames, 34.0)])
    cams = simulate_camera_trajectory(fids, ts, ball_xy, np.ones(n_frames, dtype=bool), DEFAULT_CAMERA_POLICIES["medium_broadcast"], seed=42)
    est_cams = simulate_estimated_camera_observations(cams, CAMERA_NOISE_PRESETS["realistic_primary"], seed=5001)

    base_pdata = PeriodTrackingData(
        dataset="syn", match_id="SYN-META", period=1, pitch_length_m=105.0, pitch_width_m=68.0,
        source_fps=25.0, inference_fps=5.0, ball_frame_ids_full=fids, ball_timestamps_full=ts,
        ball_xy_full=ball_xy, ball_observed_full=np.ones(n_frames, dtype=bool), sample_indices_in_full=fids,
        frame_ids=fids, timestamps_s=ts,
        entity_ids=[f"E_{i:02d}" for i in range(n_ent)],
        entity_types=["goalkeeper" if i in (0, 6) else "player" for i in range(n_ent)],
        team_ids=["HOME" if i < 6 else "AWAY" for i in range(n_ent)],
        roles=[""] * n_ent, positions_xy=pos, gt_available=np.ones((n_frames, n_ent), dtype=bool),
    )

    # Build stream 1 from original ordering; build stream 2 by permuting persistent entity columns AND relabeling
    # persistent entity IDs, while preserving the EXACT same anonymous frame observations (pure metamorphic test!)
    stream1, truth1 = build_level_a_fragmented_period(base_pdata, obs_xy, cats, est_cams, seed=6105)

    perm = [7, 2, 11, 0, 5, 9, 4, 1, 10, 6, 3, 8]
    old_to_new_eid = {f"E_{old_i:02d}": f"PERM_ID_{new_pos:02d}" for new_pos, old_i in enumerate(perm)}

    # Construct strictly equivalent truth under permuted persistent IDs using the EXACT same anonymous stream1
    # AND also test fresh build_level_a_fragmented_period on permuted arrays!
    pdata_perm = PeriodTrackingData(
        dataset="syn", match_id="SYN-META", period=1, pitch_length_m=105.0, pitch_width_m=68.0,
        source_fps=25.0, inference_fps=5.0, ball_frame_ids_full=fids, ball_timestamps_full=ts,
        ball_xy_full=ball_xy, ball_observed_full=np.ones(n_frames, dtype=bool), sample_indices_in_full=fids,
        frame_ids=fids, timestamps_s=ts,
        entity_ids=[old_to_new_eid[base_pdata.entity_ids[k]] for k in perm],
        entity_types=[base_pdata.entity_types[k] for k in perm],
        team_ids=[base_pdata.team_ids[k] for k in perm],
        roles=[""] * n_ent, positions_xy=pos[:, perm, :], gt_available=np.ones((n_frames, n_ent), dtype=bool),
    )
    stream2, truth2 = build_level_a_fragmented_period(
        pdata_perm, obs_xy[:, perm, :], cats[:, perm], est_cams, seed=6105
    )

    cfg = DEFAULT_ASSOCIATION_CONFIGS["R5_global_bipartite"]
    out1 = run_online_association_period(stream1, cfg)
    out2 = run_online_association_period(stream2, cfg)
    m1 = evaluate_association_period(out1, truth1)
    m2 = evaluate_association_period(out2, truth2)

    assert m1["counts"]["reentries"] == m2["counts"]["reentries"] == 7
    assert m1["association"]["f1"] == pytest.approx(m2["association"]["f1"], abs=1e-12)
    assert m1["association"]["correct_reentry_rate"] == pytest.approx(m2["association"]["correct_reentry_rate"], abs=1e-12)
    assert m1["confidence"]["assoc_nll_nats"] == pytest.approx(m2["confidence"]["assoc_nll_nats"], abs=1e-12)
    assert m1["confidence"]["brier_score"] == pytest.approx(m2["confidence"]["brier_score"], abs=1e-12)

    # Match equivalent anonymous re-entry events by (frame_index, obs_xy) and assert identical per-event decisions & probs!
    def _event_sig(dec):
        return (dec.frame_index, round(dec.obs_xy[0], 6), round(dec.obs_xy[1], 6))

    d1_map = {_event_sig(d): d for d in out1.decisions if not truth1.tracklet_truths[d.tracklet_id].is_first_appearance}
    d2_map = {_event_sig(d): d for d in out2.decisions if not truth2.tracklet_truths[d.tracklet_id].is_first_appearance}
    assert set(d1_map.keys()) == set(d2_map.keys())
    for sig in d1_map:
        assert d1_map[sig].decision == d2_map[sig].decision
        assert d1_map[sig].assigned_prob == pytest.approx(d2_map[sig].assigned_prob, abs=1e-10)
        assert d1_map[sig].unknown_prob == pytest.approx(d2_map[sig].unknown_prob, abs=1e-10)


def test_r5_consistent_candidate_graph_forbids_pruned_edge_selection():
    """Week 6.1.1: Consistent R5 never selects an edge removed by candidate pruning; legacy diagnostic detects it."""
    # K=3 tracklets, M=5 dormant identities, max_edges_per_row=2:
    # - r0 retains columns {0, 1}; column 2 (ll=8.0) is pruned out of active_mask[0].
    # - r1 strongly claims column 0 (ll=15.0); r2 strongly claims column 1 (ll=15.0).
    # Legacy unpruned Hungarian selects r0->2 (pruned, marg=0), r1->0, r2->1.
    # Consistent R5 operates strictly on active_mask & (marg >= tau) and never selects pruned edge (0, 2).
    ll_mat = np.array(
        [
            [10.0, 9.9, 8.0, -20.0, -20.0],
            [15.0, -20.0, -20.0, -20.0, -20.0],
            [-20.0, 15.0, -20.0, -20.0, -20.0],
        ],
        dtype=np.float64,
    )
    unk_ll = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    marg_m, marg_u, diag = _compute_jpda_bipartite_marginals(
        ll_mat, unk_ll, prune_delta_nats=14.0, max_edges_per_row=2, exact_max_k=6, return_diagnostics=True
    )
    active_mask = diag["active_mask"]
    assert not bool(active_mask[0, 2])
    assert marg_m[0, 2] == 0.0
    assert diag["max_row_sum_err"] < 1e-10
    assert diag["max_col_cap_violation"] < 1e-10

    chosen_cons, adiag = _solve_r5_global_assignment(
        ll_mat, unk_ll, marg_m, marg_u, active_mask, tau_accept=0.65, legacy_unpruned_hungarian=False
    )
    assert adiag["n_legacy_hungarian_selected_pruned_edge"] == 1
    assert adiag["n_legacy_hungarian_rejected_zero_marginal"] == 1
    assert adiag["n_consistent_pruned_violations"] == 0
    assert adiag["n_consistent_threshold_violations"] == 0
    assert chosen_cons == [None, 0, 1]
    for r_i, c_i in enumerate(chosen_cons):
        if c_i is not None:
            assert bool(active_mask[r_i, c_i])
            assert marg_m[r_i, c_i] >= 0.65


def test_r5_below_threshold_edge_cannot_block_confident_alternative():
    """Week 6.1.1: A sub-threshold Hungarian edge must not block another tracklet's confident (>=tau) match."""
    # Exact 2x9 bipartite instance where:
    # - Single-matching MAP is (r0->j0, r1->unk) with weight 5.0 + (-1.0) = 4.0 > 3.1 + 0.85 = 3.95.
    # - Exact JPDA marginals give marg[r0, j0] ~= 0.101 < 0.65, while marg[r1, j0] ~= 0.776 >= 0.65!
    # - Legacy post-thresholded Hungarian picks r0->j0, drops it (< 0.65), and leaves BOTH [None, None],
    #   blocking confident r1->j0!
    # - Consistent acceptable-edge R5 excludes sub-threshold edges first and cleanly accepts [None, 0].
    ll_mat = np.full((2, 9), -20.0, dtype=np.float64)
    ll_mat[0, 0] = 5.0
    ll_mat[0, 1:] = 3.1
    ll_mat[1, 0] = 0.85
    unk_ll = np.array([0.0, -1.0], dtype=np.float64)

    marg_m, marg_u, diag = _compute_jpda_bipartite_marginals(
        ll_mat, unk_ll, prune_delta_nats=14.0, max_edges_per_row=10, exact_max_k=6, return_diagnostics=True
    )
    active_mask = diag["active_mask"]
    assert marg_m[0, 0] < 0.20
    assert marg_m[1, 0] > 0.75

    chosen_legacy, diag_leg = _solve_r5_global_assignment(
        ll_mat, unk_ll, marg_m, marg_u, active_mask, tau_accept=0.65, legacy_unpruned_hungarian=True
    )
    chosen_cons, diag_cons = _solve_r5_global_assignment(
        ll_mat, unk_ll, marg_m, marg_u, active_mask, tau_accept=0.65, legacy_unpruned_hungarian=False
    )
    assert chosen_legacy == [None, None], "Legacy post-thresholding should exhibit sub-threshold blocking"
    assert chosen_cons == [None, 0], "Consistent R5 must unblock confident r1->j0"
    assert diag_cons["n_subthreshold_blocking_events"] == 1
    assert diag_cons["n_subthreshold_blocking_rows"] == 1
    assert diag_cons["n_consistent_pruned_violations"] == 0
    assert diag_cons["n_consistent_threshold_violations"] == 0
    assert diag_leg["n_legacy_hungarian_rejected_pos_below_tau"] == 1


def test_r5_accepted_edges_satisfy_graph_threshold_and_marginal_constraints():
    """Week 6.1.1: Across exact, pruned, isolated, and BP regimes, row/col/graph/threshold invariants always hold."""
    rng = np.random.default_rng(6110)
    for k_n, m_n, max_e in ((1, 8, 3), (2, 6, 3), (4, 5, 3), (8, 7, 4), (9, 12, 5)):
        ll_mat = rng.normal(-4.0, 3.0, size=(k_n, m_n))
        unk_ll = rng.normal(-5.5, 1.0, size=(k_n,))
        marg_m, marg_u, diag = _compute_jpda_bipartite_marginals(
            ll_mat, unk_ll, prune_delta_nats=14.0, max_edges_per_row=max_e, exact_max_k=6, bp_iters=80, return_diagnostics=True
        )
        active_mask = diag["active_mask"]

        # 1. Exact row normalization & dormant column capacity <= 1 (zero cross-component bleed!)
        assert diag["max_row_sum_err"] < 1e-9
        assert diag["max_col_cap_violation"] < 1e-9
        # 2. Zero marginal mass outside retained candidate graph
        assert np.all(marg_m[~active_mask] == 0.0)

        for tau in (0.35, 0.50, 0.65, 0.85):
            chosen, adiag = _solve_r5_global_assignment(
                ll_mat, unk_ll, marg_m, marg_u, active_mask, tau_accept=tau, legacy_unpruned_hungarian=False
            )
            assert adiag["n_consistent_pruned_violations"] == 0
            assert adiag["n_consistent_threshold_violations"] == 0
            # Global 1-to-1 matching check
            assigned_cols = [c for c in chosen if c is not None]
            assert len(assigned_cols) == len(set(assigned_cols))
            for r_i, c_i in enumerate(chosen):
                if c_i is not None:
                    assert bool(active_mask[r_i, c_i])
                    assert marg_m[r_i, c_i] >= tau
                    assert marg_m[r_i, c_i] >= marg_u[r_i]
            # For tau > 0.5, row & col sums <= 1 imply every acceptable edge is disjoint and must be accepted!
            if tau > 0.5:
                expected_accept = np.argwhere(active_mask & (marg_m >= tau) & (marg_m >= marg_u[:, None]))
                assert len(assigned_cols) == len(expected_accept)
                for r_i, c_i in expected_accept:
                    assert chosen[int(r_i)] == int(c_i)


def test_gt_predecessor_pruning_accounting_is_eval_only():
    """Week 6.1.1: Evaluation-only metrics accurately count when a true entity's dormant edge is pruned."""
    from identity.fragmentation import FragmentationGroundTruth, TrackletBirthTruth

    # 4 dormant players at x = 20, 22, 24, 90 (E_3 is far at x=90 so its edge to x=21 gets pruned under delta=14)
    # 2 simultaneous re-entries at x=21.0 and x=23.0 -> triggers K>=2 pruning!
    # True entity of TRK_RE_FAR is E_3 (so its dormant predecessor TRK_D3 is pruned out of active_mask!).
    xs = [20.0, 22.0, 24.0, 90.0]
    frames = []
    for t in range(4):
        frames.append(
            AnonymousFrameObservation(
                frame_index=t, frame_id=t, timestamp_s=t * 0.2,
                tracklet_ids=tuple(f"TRK_D{i}" for i in range(4)),
                positions_xy=np.column_stack([xs, np.full(4, 34.0)]),
                noisy_team_ids=("T0",) * 4, appearance_vecs=None, est_camera=None,
            )
        )
    for t in range(4, 8):
        frames.append(AnonymousFrameObservation(t, t, t * 0.2, (), np.zeros((0, 2)), (), None, None))
    frames.append(
        AnonymousFrameObservation(
            frame_index=8, frame_id=8, timestamp_s=1.6,
            tracklet_ids=("TRK_RE_NEAR", "TRK_RE_FAR"),
            positions_xy=np.array([[20.2, 34.0], [22.2, 34.0]]),
            noisy_team_ids=("T0", "T0"), appearance_vecs=None, est_camera=None,
        )
    )
    stream = FragmentedPeriodStream("level_a_synthetic_fragmentation", "syn", "SYN-PRUNE", 1, 105.0, 68.0, 5.0, ("T0", "T1"), "clean_team", frames)
    cfg = AssociationConfig(
        method_id="R5", mode="R5", spatial_prior="b2", use_team_cue=True,
        jpda_prune_delta_nats=14.0, jpda_max_edges_per_row=2, tau_accept=0.65,
    )
    out = run_online_association_period(stream, cfg)
    dec_far = [d for d in out.decisions if d.tracklet_id == "TRK_RE_FAR"][0]
    assert "TRK_D3" in dec_far.pruned_candidate_last_tracklets

    t2e, truths = {}, {}
    for i in range(4):
        tid = f"TRK_D{i}"
        t2e[tid] = f"E_{i}"
        truths[tid] = TrackletBirthTruth(tid, 0, 0, 0.0, 3, 0.6, 4, f"E_{i}", "T0", "player", True, None, None, "initial_birth", "initial_birth", None, (xs[i], 34.0), None, 0, 0, 2.0, False)
    t2e["TRK_RE_NEAR"] = "E_0"
    truths["TRK_RE_NEAR"] = TrackletBirthTruth("TRK_RE_NEAR", 8, 8, 1.6, 8, 1.6, 1, "E_0", "T0", "player", False, "TRK_D0", 1.0, "(0.5,2]s", "camera_excluded_offscreen", 0.2, (20.2, 34.0), (20.0, 34.0), 2, 2, 2.0, False)
    t2e["TRK_RE_FAR"] = "E_3"
    truths["TRK_RE_FAR"] = TrackletBirthTruth("TRK_RE_FAR", 8, 8, 1.6, 8, 1.6, 1, "E_3", "T0", "player", False, "TRK_D3", 1.0, "(0.5,2]s", "camera_excluded_offscreen", 67.8, (22.2, 34.0), (90.0, 34.0), 2, 2, 2.0, False)
    truth = FragmentationGroundTruth("syn", "SYN-PRUNE", 1, t2e, truths, list(truths.keys()))

    res = evaluate_association_period(out, truth)
    assert res["confidence"]["n_gt_predecessor_in_dormant"] == 2
    assert res["confidence"]["n_gt_predecessor_completely_pruned"] == 1
    assert res["confidence"]["marginal_distribution_scope"] == "complete_retained_edges"
    assert "independent_row" in res["confidence"]["pruning_mass_diagnostic_kind"]
