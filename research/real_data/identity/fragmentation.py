"""Week 6 strict identity-fragmentation protocol (Level A synthetic & Level B real broadcast).

STRICT NON-LEAKAGE ARCHITECTURE:
- Preprocessing produces TWO completely separate objects:
    1. `FragmentedPeriodStream`: contains ONLY anonymous local tracklet IDs (`TRK_XXXXXX`),
       observed 2D pitch coordinates, optional noisy team cues, optional real image appearance
       descriptors (Level B only; strictly `None` on Level A), and sanitized uncertain camera
       observations (`EstimatedCameraObservation`). Never carries persistent `entity_ids`,
       true visibility categories, or hidden ground truth.
    2. `FragmentationGroundTruth`: evaluation-only mapping from anonymous `TRK_XXXXXX` to
       persistent `entity_id`, true team, gap cause, gap duration, simultaneous re-entry count,
       crowd proximity, and full-pitch ground-truth positions for downstream spatial scoring.
       NEVER passed to any online estimator or associator.
- Anonymous tracklet IDs and per-frame ordering are randomly permuted using a deterministic
  seed so neither string sort order nor array indices can leak entity identity or team grouping.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from evaluation.data_loader import PeriodTrackingData
from visibility.camera_uncertainty import EstimatedCameraObservation
from visibility.visibility_sim import (
    VIS_CAMERA_EXCLUDED,
    VIS_IN_FOV_DETECTOR_MISS,
    VIS_VISIBLE_DETECTED,
)


GAP_DURATION_BANDS: tuple[tuple[str, float, float], ...] = (
    ("(0,0.5]s", 0.0, 0.5),
    ("(0.5,2]s", 0.5, 2.0),
    ("(2,5]s", 2.0, 5.0),
    ("(5,10]s", 5.0, 10.0),
    (">10s", 10.0, float("inf")),
)


@dataclass(frozen=True)
class TeamNoiseConfig:
    """Observable team-label quality model (never assumes clean team labels in deployment)."""

    flip_prob: float = 0.0          # Probability a visible observation's team label flips to opposite team
    drop_prob: float = 0.0          # Probability team label is missing/None on an observation
    per_tracklet_correlated: bool = True  # If True, team errors persist across a tracklet (realistic!)
    label: str = "clean_team"


TEAM_NOISE_PRESETS: dict[str, TeamNoiseConfig] = {
    "clean_team": TeamNoiseConfig(flip_prob=0.0, drop_prob=0.0, label="clean_team"),
    "noisy_team_5pct": TeamNoiseConfig(flip_prob=0.05, drop_prob=0.02, label="noisy_team_5pct"),
    "noisy_team_15pct": TeamNoiseConfig(flip_prob=0.15, drop_prob=0.05, label="noisy_team_15pct"),
    "noisy_team_30pct": TeamNoiseConfig(flip_prob=0.30, drop_prob=0.10, label="noisy_team_30pct"),
    "no_team": TeamNoiseConfig(flip_prob=0.0, drop_prob=1.0, label="no_team"),
}


@dataclass(frozen=True)
class AnonymousFrameObservation:
    """Causal, sanitized single-frame input visible to online identity association & tracking."""

    frame_index: int
    frame_id: int
    timestamp_s: float
    tracklet_ids: tuple[str, ...]          # Shuffled anonymous local tracklet IDs active at this frame
    positions_xy: np.ndarray               # (M, 2) observed pitch coordinates in GoalX metres
    noisy_team_ids: tuple[str | None, ...] # Observable (possibly noisy/None) team cue per tracklet
    appearance_vecs: np.ndarray | None     # (M, D) real visual descriptor (Level B ONLY; None on Level A)
    est_camera: EstimatedCameraObservation | None


@dataclass
class FragmentedPeriodStream:
    """Complete sanitized anonymous tracklet stream for one period (sole input to online inference)."""

    evidence_level: str                    # "level_a_synthetic_fragmentation" or "level_b_real_broadcast"
    dataset: str
    match_id: str
    period: int
    pitch_length_m: float
    pitch_width_m: float
    fps: float
    known_team_vocab: tuple[str, ...]      # Observable team identifiers (e.g., ("team_A", "team_B"))
    team_noise_label: str
    frames: list[AnonymousFrameObservation]


@dataclass(frozen=True)
class TrackletBirthTruth:
    """Evaluation-only ground-truth metadata for one anonymous tracklet birth event."""

    tracklet_id: str
    birth_frame_index: int
    birth_frame_id: int
    birth_timestamp_s: float
    death_frame_index: int
    death_timestamp_s: float
    n_frames: int
    true_entity_id: str
    true_team_id: str
    true_entity_type: str                  # "player" or "goalkeeper"
    is_first_appearance: bool              # True => optimal decision is I_unknown (new identity birth)
    true_parent_tracklet_id: str | None    # Previous tracklet of the same true entity (None if first)
    gap_duration_s: float | None           # t_birth - t_prev_death (None if first)
    gap_band: str                          # "initial_birth" or one of GAP_DURATION_BANDS labels
    gap_cause: str                         # "initial_birth", "camera_excluded_offscreen", "in_fov_detector_miss", "mixed", "real_broadcast_gap"
    displacement_m: float | None           # ||p_birth - p_prev_death||_2
    birth_xy: tuple[float, float]
    prev_death_xy: tuple[float, float] | None
    simultaneous_reentries_same_frame: int # Count of re-entering tracklets born on this exact frame
    simultaneous_reentries_window: int     # Count of re-entering tracklets born within ±0.4 s
    nearest_same_team_m: float | None      # Distance to closest other active same-team entity at birth
    is_goalkeeper: bool


@dataclass
class FragmentationGroundTruth:
    """STRICTLY EVALUATION-ONLY truth structure — NEVER passed to inference or association."""

    dataset: str
    match_id: str
    period: int
    tracklet_to_entity: dict[str, str]
    tracklet_truths: dict[str, TrackletBirthTruth]
    birth_order_tracklet_ids: list[str]
    # Optional full-pitch GT arrays (populated on Level A for downstream spatial scoring; None on Level B)
    frame_ids: np.ndarray | None = None
    timestamps_s: np.ndarray | None = None
    entity_ids: list[str] | None = None
    entity_types: list[str] | None = None
    team_ids: list[str] | None = None
    positions_xy: np.ndarray | None = None      # (T, N, 2)
    gt_available: np.ndarray | None = None      # (T, N)
    visibility_categories: np.ndarray | None = None  # (T, N)


def gap_band_label(gap_s: float | None) -> str:
    if gap_s is None:
        return "initial_birth"
    for label, lo, hi in GAP_DURATION_BANDS:
        if lo < gap_s <= hi:
            return label
    return ">10s"


def build_level_a_fragmented_period(
    pdata: PeriodTrackingData,
    obs_xy: np.ndarray,
    visibility_categories: np.ndarray,
    est_cameras: list[EstimatedCameraObservation] | None,
    *,
    team_noise: TeamNoiseConfig = TEAM_NOISE_PRESETS["clean_team"],
    seed: int = 6001,
    min_tracklet_frames: int = 1,
) -> tuple[FragmentedPeriodStream, FragmentationGroundTruth]:
    """Fragment full-pitch PeriodTrackingData + camera-masked observations into anonymous tracklets.

    Every contiguous visible segment of an entity receives a freshly randomized anonymous local
    tracklet ID (`TRK_XXXXXX`). Any interruption (camera exit OR in-FOV detector miss OR GT gap)
    breaks the tracklet so the online estimator NEVER sees persistent entity IDs.
    """
    t_len, n_ent, _ = obs_xy.shape
    rng = np.random.default_rng(seed)

    # Anonymize team labels into generic observable tokens ("T0", "T1") so provider club names never leak
    raw_teams = sorted({str(t).strip() for t in pdata.team_ids if str(t).strip()})
    # Randomly permute team token assignment too so team index doesn't encode home/away order
    team_perm = rng.permutation(len(raw_teams))
    raw_to_anon_team = {raw_teams[int(k)]: f"T{idx}" for idx, k in enumerate(team_perm)}
    anon_team_vocab = tuple(sorted(raw_to_anon_team.values()))

    # 1. Extract all contiguous visible segments per true entity
    raw_segments: list[dict[str, object]] = []
    for i in range(n_ent):
        vis = np.all(np.isfinite(obs_xy[:, i, :]), axis=1)
        if not np.any(vis):
            continue
        # Find contiguous True runs
        padded = np.concatenate([[False], vis, [False]])
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1  # inclusive end index

        prev_seg_idx: int | None = None
        for s_idx, e_idx in zip(starts, ends):
            n_f = int(e_idx - s_idx + 1)
            if n_f < min_tracklet_frames:
                continue
            seg_rec: dict[str, object] = {
                "entity_idx": i,
                "entity_id": pdata.entity_ids[i],
                "entity_type": pdata.entity_types[i],
                "raw_team": str(pdata.team_ids[i]).strip(),
                "anon_team": raw_to_anon_team.get(str(pdata.team_ids[i]).strip(), ""),
                "s_idx": int(s_idx),
                "e_idx": int(e_idx),
                "n_frames": n_f,
                "prev_seg_idx": prev_seg_idx,
            }
            prev_seg_idx = len(raw_segments)
            raw_segments.append(seg_rec)

    # 2. Assign randomized anonymous tracklet IDs (decorrelated from entity order AND birth order!)
    n_segs = len(raw_segments)
    random_num_pool = rng.permutation(max(100000, n_segs * 10))[:n_segs]
    for idx, seg in enumerate(raw_segments):
        seg["tracklet_id"] = f"TRK_{int(random_num_pool[idx]):06d}"

    # 3. Assign observable noisy team cues per tracklet/observation (strictly non-leaky)
    def _corrupt_team(true_t: str) -> str | None:
        if not true_t or len(anon_team_vocab) == 0:
            return None
        if rng.random() < team_noise.drop_prob:
            return None
        if rng.random() < team_noise.flip_prob and len(anon_team_vocab) >= 2:
            others = [t for t in anon_team_vocab if t != true_t]
            return str(others[int(rng.integers(0, len(others)))])
        return true_t

    tracklet_base_team: list[str | None] = []
    for seg in raw_segments:
        if team_noise.per_tracklet_correlated:
            tracklet_base_team.append(_corrupt_team(str(seg["anon_team"])))
        else:
            tracklet_base_team.append(str(seg["anon_team"]) or None)

    # 4. Precompute simultaneous re-entry counts across birth frames
    reentry_birth_frames = [
        int(seg["s_idx"]) for seg in raw_segments if seg["prev_seg_idx"] is not None
    ]
    reentry_birth_ts = np.array(
        [float(pdata.timestamps_s[f]) for f in reentry_birth_frames], dtype=np.float64
    )
    frame_reentry_counts: dict[int, int] = {}
    for f in reentry_birth_frames:
        frame_reentry_counts[f] = frame_reentry_counts.get(f, 0) + 1

    # 5. Build evaluation-only TrackletBirthTruth records & per-frame active tracklet index
    frame_active_segs: list[list[int]] = [[] for _ in range(t_len)]
    tracklet_to_entity: dict[str, str] = {}
    tracklet_truths: dict[str, TrackletBirthTruth] = {}

    for seg_idx, seg in enumerate(raw_segments):
        tid = str(seg["tracklet_id"])
        i = int(seg["entity_idx"])
        s_idx = int(seg["s_idx"])
        e_idx = int(seg["e_idx"])
        for t in range(s_idx, e_idx + 1):
            frame_active_segs[t].append(seg_idx)

        tracklet_to_entity[tid] = str(seg["entity_id"])
        birth_xy = (float(obs_xy[s_idx, i, 0]), float(obs_xy[s_idx, i, 1]))
        prev_idx = seg["prev_seg_idx"]
        if prev_idx is None:
            is_first = True
            parent_tid = None
            gap_s = None
            gap_cause = "initial_birth"
            disp_m = None
            prev_xy = None
            sim_same = 0
            sim_win = 0
        else:
            pseg = raw_segments[int(prev_idx)]
            is_first = False
            parent_tid = str(pseg["tracklet_id"])
            pe = int(pseg["e_idx"])
            gap_s = float(pdata.timestamps_s[s_idx] - pdata.timestamps_s[pe])
            prev_xy_arr = obs_xy[pe, i, :]
            prev_xy = (float(prev_xy_arr[0]), float(prev_xy_arr[1]))
            disp_m = float(np.linalg.norm(obs_xy[s_idx, i, :] - prev_xy_arr))
            gap_cats = visibility_categories[pe + 1 : s_idx, i]
            n_gap = len(gap_cats)
            n_off = int(np.sum(gap_cats == VIS_CAMERA_EXCLUDED))
            n_miss = int(np.sum(gap_cats == VIS_IN_FOV_DETECTOR_MISS))
            if n_gap > 0 and n_off == n_gap:
                gap_cause = "camera_excluded_offscreen"
            elif n_gap > 0 and n_miss == n_gap:
                gap_cause = "in_fov_detector_miss"
            elif n_gap > 0 and n_off >= n_miss:
                gap_cause = "camera_excluded_offscreen"
            else:
                gap_cause = "mixed"
            sim_same = int(frame_reentry_counts.get(s_idx, 1))
            t_b = float(pdata.timestamps_s[s_idx])
            sim_win = int(np.sum(np.abs(reentry_birth_ts - t_b) <= 0.4001))

        # Distance to nearest OTHER visible same-team player at birth (crowd/crossing proxy)
        min_d: float | None = None
        my_team = str(seg["raw_team"])
        for j in range(n_ent):
            if j == i or str(pdata.team_ids[j]).strip() != my_team:
                continue
            if np.all(np.isfinite(obs_xy[s_idx, j, :])):
                d = float(np.linalg.norm(obs_xy[s_idx, j, :] - obs_xy[s_idx, i, :]))
                if min_d is None or d < min_d:
                    min_d = d

        tracklet_truths[tid] = TrackletBirthTruth(
            tracklet_id=tid,
            birth_frame_index=s_idx,
            birth_frame_id=int(pdata.frame_ids[s_idx]),
            birth_timestamp_s=float(pdata.timestamps_s[s_idx]),
            death_frame_index=e_idx,
            death_timestamp_s=float(pdata.timestamps_s[e_idx]),
            n_frames=int(seg["n_frames"]),
            true_entity_id=str(seg["entity_id"]),
            true_team_id=str(seg["anon_team"]),
            true_entity_type=str(seg["entity_type"]),
            is_first_appearance=is_first,
            true_parent_tracklet_id=parent_tid,
            gap_duration_s=gap_s,
            gap_band=gap_band_label(gap_s),
            gap_cause=gap_cause,
            displacement_m=disp_m,
            birth_xy=birth_xy,
            prev_death_xy=prev_xy,
            simultaneous_reentries_same_frame=sim_same,
            simultaneous_reentries_window=sim_win,
            nearest_same_team_m=min_d,
            is_goalkeeper=(str(seg["entity_type"]) == "goalkeeper"),
        )

    # 6. Build sanitized frame-by-frame stream with shuffled per-frame ordering
    est_cam_by_fid = {ec.frame_id: ec for ec in est_cameras} if est_cameras is not None else {}
    frames: list[AnonymousFrameObservation] = []
    for t in range(t_len):
        active_idxs = frame_active_segs[t]
        if len(active_idxs) > 1:
            order = rng.permutation(len(active_idxs))
            active_idxs = [active_idxs[int(k)] for k in order]

        tids: list[str] = []
        pts = np.zeros((len(active_idxs), 2), dtype=np.float64)
        teams: list[str | None] = []
        for pos_k, seg_idx in enumerate(active_idxs):
            seg = raw_segments[seg_idx]
            i = int(seg["entity_idx"])
            tids.append(str(seg["tracklet_id"]))
            pts[pos_k, :] = obs_xy[t, i, :]
            if team_noise.per_tracklet_correlated:
                teams.append(tracklet_base_team[seg_idx])
            else:
                teams.append(_corrupt_team(str(seg["anon_team"])))

        fid = int(pdata.frame_ids[t])
        frames.append(
            AnonymousFrameObservation(
                frame_index=t,
                frame_id=fid,
                timestamp_s=float(pdata.timestamps_s[t]),
                tracklet_ids=tuple(tids),
                positions_xy=pts,
                noisy_team_ids=tuple(teams),
                appearance_vecs=None,  # Strictly None on Level A (no broadcast imagery!)
                est_camera=est_cam_by_fid.get(fid),
            )
        )

    birth_order = [
        t.tracklet_id
        for t in sorted(
            tracklet_truths.values(),
            key=lambda x: (x.birth_frame_index, x.tracklet_id),
        )
    ]

    stream = FragmentedPeriodStream(
        evidence_level="level_a_synthetic_fragmentation",
        dataset=pdata.dataset,
        match_id=pdata.match_id,
        period=pdata.period,
        pitch_length_m=pdata.pitch_length_m,
        pitch_width_m=pdata.pitch_width_m,
        fps=pdata.inference_fps,
        known_team_vocab=anon_team_vocab,
        team_noise_label=team_noise.label,
        frames=frames,
    )
    truth = FragmentationGroundTruth(
        dataset=pdata.dataset,
        match_id=pdata.match_id,
        period=pdata.period,
        tracklet_to_entity=tracklet_to_entity,
        tracklet_truths=tracklet_truths,
        birth_order_tracklet_ids=birth_order,
        frame_ids=pdata.frame_ids,
        timestamps_s=pdata.timestamps_s,
        entity_ids=list(pdata.entity_ids),
        entity_types=list(pdata.entity_types),
        team_ids=[raw_to_anon_team.get(str(t).strip(), "") for t in pdata.team_ids],
        positions_xy=pdata.positions_xy,
        gt_available=pdata.gt_available,
        visibility_categories=visibility_categories,
    )
    return stream, truth
