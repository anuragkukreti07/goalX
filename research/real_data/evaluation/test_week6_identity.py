"""Week 6 deterministic tests: fragmentation isolation, permutation invariance, causality,
1-to-1 global assignment, unknown-tracklet handling, ambiguity abstention, and uncertainty growth."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.data_loader import PeriodTrackingData
from identity.association import (
    AssociationConfig,
    DEFAULT_ASSOCIATION_CONFIGS,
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
