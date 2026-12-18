"""Week 6 Level B: Real Broadcast Visible-Player Tracking & Appearance-Assisted Re-Entry (SoccerNet GSR).

Reads real 1080p broadcast sequences directly from `data/external/soccernet-gsr-2024/valid.zip`
without extracting giant directories to disk.

EVIDENCE BOUNDARY (Level B vs Level C):
- Uses REAL broadcast RGB frames, REAL camera pan/zoom exits, REAL visual occlusions, and REAL
  player bounding boxes & pitch projections (`bbox_pitch`) from SoccerNet GSR 2024 validation.
- Extracts strictly CAUSAL, training-free torso+shorts HSV/Lab appearance descriptors from actual
  1080p image crops strictly at frames `<= t` (ZERO future frames, ZERO fabricated embeddings).
- Explicitly NOT Level C deployment: `bbox_image` and `bbox_pitch` come from SoccerNet GSR labels
  rather than an end-to-end live detector + image-derived homography estimator, and SoccerNet GSR
  does NOT annotate hidden off-screen ground-truth coordinates while players are out of frame.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import zipfile
import cv2
import numpy as np

from identity.fragmentation import (
    AnonymousFrameObservation,
    FragmentationGroundTruth,
    FragmentedPeriodStream,
    TrackletBirthTruth,
    gap_band_label,
)


def extract_causal_crop_descriptor(bgr_img: np.ndarray, bbox_image: dict[str, Any]) -> np.ndarray | None:
    """Extract a strictly single-frame (causal) 57-dim torso+shorts HSV/Lab appearance descriptor."""
    if bgr_img is None or bgr_img.size == 0:
        return None
    h_img, w_img = bgr_img.shape[:2]
    x = int(round(float(bbox_image.get("x", 0.0))))
    y = int(round(float(bbox_image.get("y", 0.0))))
    w = int(round(float(bbox_image.get("w", 0.0))))
    h = int(round(float(bbox_image.get("h", 0.0))))
    if w < 6 or h < 12:
        return None

    x0 = max(0, min(x, w_img - 1))
    y0 = max(0, min(y, h_img - 1))
    x1 = max(x0 + 1, min(x + w, w_img))
    y1 = max(y0 + 1, min(y + h, h_img))
    crop = bgr_img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch < 8 or cw < 4:
        return None

    # Upper torso (jersey): y in [15%, 52%], x in [20%, 80%]
    ty0, ty1 = max(0, int(0.15 * ch)), max(1, int(0.52 * ch))
    tx0, tx1 = max(0, int(0.20 * cw)), max(1, int(0.80 * cw))
    torso = crop[ty0:ty1, tx0:tx1]
    # Lower shorts/legs: y in [52%, 82%], x in [22%, 78%]
    sy0, sy1 = max(ty1, int(0.52 * ch)), max(ty1 + 1, min(ch, int(0.82 * ch)))
    sx0, sx1 = max(0, int(0.22 * cw)), max(1, int(0.78 * cw))
    shorts = crop[sy0:sy1, sx0:sx1]
    if torso.size == 0 or shorts.size == 0:
        return None

    t_hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    t_lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).astype(np.float64) / 255.0
    # 8 Hue x 4 Sat histogram = 32 dims
    t_hist = cv2.calcHist([t_hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).ravel().astype(np.float64)
    t_hist /= max(float(np.sum(t_hist)), 1e-8)
    t_lab_stats = np.concatenate([np.mean(t_lab.reshape(-1, 3), axis=0), np.std(t_lab.reshape(-1, 3), axis=0)])

    s_hsv = cv2.cvtColor(shorts, cv2.COLOR_BGR2HSV)
    s_lab = cv2.cvtColor(shorts, cv2.COLOR_BGR2LAB).astype(np.float64) / 255.0
    # 8 Hue x 2 Sat histogram = 16 dims
    s_hist = cv2.calcHist([s_hsv], [0, 1], None, [8, 2], [0, 180, 0, 256]).ravel().astype(np.float64)
    s_hist /= max(float(np.sum(s_hist)), 1e-8)
    s_lab_mean = np.mean(s_lab.reshape(-1, 3), axis=0)

    # Weight jersey slightly higher than shorts
    feat = np.concatenate([1.4 * t_hist, 0.8 * t_lab_stats, 0.9 * s_hist, 0.5 * s_lab_mean])
    nrm = float(np.linalg.norm(feat))
    if not np.all(np.isfinite(feat)) or nrm < 1e-8:
        return None
    return feat / nrm


def list_soccernet_gsr_sequences(valid_zip_path: str | Path) -> list[str]:
    """Return sorted SNGS-* sequence names present in valid.zip."""
    with zipfile.ZipFile(valid_zip_path, "r") as zf:
        seqs = sorted(
            n.split("/")[0]
            for n in zf.namelist()
            if n.endswith("Labels-GameState.json") and "/" in n
        )
    return seqs


def load_soccernet_gsr_fragmented_sequence(
    valid_zip_path: str | Path,
    seq_name: str,
    *,
    sample_stride: int = 5,
    extract_appearance: bool = False,
    expose_annotated_team_diag: bool = False,
    seed: int = 6201,
) -> tuple[FragmentedPeriodStream, FragmentationGroundTruth]:
    """Build a strictly sanitized Level B FragmentedPeriodStream from one real SoccerNet GSR sequence.

    Args:
        valid_zip_path: path to `data/external/soccernet-gsr-2024/valid.zip`.
        seq_name: e.g. `"SNGS-081"`.
        sample_stride: subsample 25 fps -> 5 Hz (`sample_stride = 5`).
        extract_appearance: if True, decode real 1080p JPEG frames from `valid.zip` and extract
            strictly causal single-frame torso+shorts HSV/Lab appearance descriptors.
        expose_annotated_team_diag: if True, expose SoccerNet's annotated `team` attribute as an
            explicitly labeled diagnostic; default False (purely anonymous visual/geometric mode).
    """
    rng = np.random.default_rng(seed)
    zpath = Path(valid_zip_path)
    with zipfile.ZipFile(zpath, "r") as zf:
        label_bytes = zf.read(f"{seq_name}/Labels-GameState.json")
        data = json.loads(label_bytes.decode("utf-8"))

        imgs = sorted(data.get("images", []), key=lambda x: x["image_id"])
        sub_imgs = imgs[::sample_stride]
        t_len = len(sub_imgs)
        img_id_to_t = {im["image_id"]: t for t, im in enumerate(sub_imgs)}

        # Group player/goalkeeper annotations on sampled 5 Hz frames
        anns_by_t_and_tid: dict[tuple[int, str], dict[str, Any]] = {}
        all_true_tids: set[str] = set()
        raw_team_set: set[str] = set()

        for a in data.get("annotations", []):
            attrs = a.get("attributes") or {}
            role = str(attrs.get("role", "")).strip().lower()
            if role not in ("player", "goalkeeper"):
                continue
            iid = a.get("image_id")
            tid_raw = a.get("track_id")
            bp = a.get("bbox_pitch")
            bi = a.get("bbox_image")
            if iid not in img_id_to_t or tid_raw is None or bp is None or bi is None:
                continue
            xm = bp.get("x_bottom_middle")
            ym = bp.get("y_bottom_middle")
            if xm is None or ym is None or not (np.isfinite(xm) and np.isfinite(ym)):
                continue
            t = img_id_to_t[iid]
            eid = f"{seq_name}:trk:{tid_raw}"
            all_true_tids.add(eid)
            team_raw = str(attrs.get("team", "")).strip().lower()
            if team_raw in ("left", "right"):
                raw_team_set.add(team_raw)
            anns_by_t_and_tid[(t, eid)] = {
                "xy": np.array([float(xm) + 52.5, float(ym) + 34.0], dtype=np.float64),
                "bbox_image": bi,
                "role": role,
                "team": team_raw if team_raw in ("left", "right") else "",
            }

        entity_ids = sorted(all_true_tids)
        n_ent = len(entity_ids)
        eid_to_col = {e: i for i, e in enumerate(entity_ids)}

        # Anonymize team labels if diagnostic is enabled
        raw_teams = sorted(raw_team_set)
        team_perm = rng.permutation(len(raw_teams)) if raw_teams else np.array([], dtype=int)
        raw_to_anon_team = {raw_teams[int(k)]: f"T{idx}" for idx, k in enumerate(team_perm)}
        anon_team_vocab = tuple(sorted(raw_to_anon_team.values())) if expose_annotated_team_diag else ()

        # Build (T, N) observation availability and extract contiguous visible runs
        vis_mask = np.zeros((t_len, n_ent), dtype=bool)
        obs_xy = np.full((t_len, n_ent, 2), np.nan, dtype=np.float64)
        ent_roles = ["player"] * n_ent
        ent_teams = [""] * n_ent
        for (t, eid), info in anns_by_t_and_tid.items():
            c = eid_to_col[eid]
            vis_mask[t, c] = True
            obs_xy[t, c, :] = info["xy"]
            if info["role"] == "goalkeeper":
                ent_roles[c] = "goalkeeper"
            if info["team"]:
                ent_teams[c] = raw_to_anon_team.get(info["team"], "")

        # Extract contiguous visible tracklet segments per true track
        raw_segments: list[dict[str, Any]] = []
        for i in range(n_ent):
            vis = vis_mask[:, i]
            if not np.any(vis):
                continue
            padded = np.concatenate([[False], vis, [False]])
            starts = np.flatnonzero(~padded[:-1] & padded[1:])
            ends = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
            prev_seg_idx: int | None = None
            for s_idx, e_idx in zip(starts, ends):
                seg = {
                    "entity_idx": i,
                    "entity_id": entity_ids[i],
                    "entity_type": ent_roles[i],
                    "anon_team": ent_teams[i],
                    "s_idx": int(s_idx),
                    "e_idx": int(e_idx),
                    "n_frames": int(e_idx - s_idx + 1),
                    "prev_seg_idx": prev_seg_idx,
                }
                prev_seg_idx = len(raw_segments)
                raw_segments.append(seg)

        n_segs = len(raw_segments)
        random_pool = rng.permutation(max(100000, n_segs * 10))[:n_segs]
        for idx, seg in enumerate(raw_segments):
            seg["tracklet_id"] = f"TRK_{int(random_pool[idx]):06d}"

        # Compute simultaneous re-entry counts
        fps = 25.0 / sample_stride
        timestamps_s = np.arange(t_len, dtype=np.float64) / fps
        frame_ids = np.arange(t_len, dtype=np.int64) * sample_stride

        reentry_frames = [int(s["s_idx"]) for s in raw_segments if s["prev_seg_idx"] is not None]
        reentry_ts = np.array([float(timestamps_s[f]) for f in reentry_frames], dtype=np.float64)
        frame_reentry_counts: dict[int, int] = {}
        for f in reentry_frames:
            frame_reentry_counts[f] = frame_reentry_counts.get(f, 0) + 1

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
                gap_s = float(timestamps_s[s_idx] - timestamps_s[pe])
                prev_xy_arr = obs_xy[pe, i, :]
                prev_xy = (float(prev_xy_arr[0]), float(prev_xy_arr[1]))
                disp_m = float(np.linalg.norm(obs_xy[s_idx, i, :] - prev_xy_arr))
                gap_cause = "real_broadcast_gap"
                sim_same = int(frame_reentry_counts.get(s_idx, 1))
                sim_win = int(np.sum(np.abs(reentry_ts - float(timestamps_s[s_idx])) <= 0.4001))

            # Nearest visible same-team player at birth
            min_d: float | None = None
            my_team = str(seg["anon_team"])
            for j in range(n_ent):
                if j == i or (my_team and ent_teams[j] != my_team):
                    continue
                if vis_mask[s_idx, j]:
                    d = float(np.linalg.norm(obs_xy[s_idx, j, :] - obs_xy[s_idx, i, :]))
                    if min_d is None or d < min_d:
                        min_d = d

            tracklet_truths[tid] = TrackletBirthTruth(
                tracklet_id=tid,
                birth_frame_index=s_idx,
                birth_frame_id=int(frame_ids[s_idx]),
                birth_timestamp_s=float(timestamps_s[s_idx]),
                death_frame_index=e_idx,
                death_timestamp_s=float(timestamps_s[e_idx]),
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

        # Build frame stream; if extract_appearance=True, decode each 5Hz JPEG strictly at frame t!
        frames: list[AnonymousFrameObservation] = []
        for t in range(t_len):
            active_idxs = frame_active_segs[t]
            if len(active_idxs) > 1:
                order = rng.permutation(len(active_idxs))
                active_idxs = [active_idxs[int(k)] for k in order]

            bgr_img = None
            if extract_appearance and active_idxs:
                fname = sub_imgs[t].get("file_name", "")
                member = f"{seq_name}/img1/{fname}"
                try:
                    raw_jpg = zf.read(member)
                    bgr_img = cv2.imdecode(np.frombuffer(raw_jpg, np.uint8), cv2.IMREAD_COLOR)
                except KeyError:
                    bgr_img = None

            tids_t: list[str] = []
            pts_t = np.zeros((len(active_idxs), 2), dtype=np.float64)
            teams_t: list[str | None] = []
            app_list: list[np.ndarray] = []
            has_any_app = False

            for pos_k, seg_idx in enumerate(active_idxs):
                seg = raw_segments[seg_idx]
                i = int(seg["entity_idx"])
                eid = str(seg["entity_id"])
                tids_t.append(str(seg["tracklet_id"]))
                pts_t[pos_k, :] = obs_xy[t, i, :]
                if expose_annotated_team_diag and seg["anon_team"]:
                    teams_t.append(str(seg["anon_team"]))
                else:
                    teams_t.append(None)

                if extract_appearance:
                    info = anns_by_t_and_tid[(t, eid)]
                    desc = extract_causal_crop_descriptor(bgr_img, info["bbox_image"])
                    if desc is not None:
                        has_any_app = True
                        app_list.append(desc)
                    else:
                        app_list.append(np.zeros(57, dtype=np.float64))

            app_arr = np.vstack(app_list) if (extract_appearance and has_any_app and app_list) else None
            frames.append(
                AnonymousFrameObservation(
                    frame_index=t,
                    frame_id=int(frame_ids[t]),
                    timestamp_s=float(timestamps_s[t]),
                    tracklet_ids=tuple(tids_t),
                    positions_xy=pts_t,
                    noisy_team_ids=tuple(teams_t),
                    appearance_vecs=app_arr,
                    est_camera=None,  # No synthetic camera frustum assumed on real SoccerNet GSR!
                )
            )

    birth_order = [
        tr.tracklet_id
        for tr in sorted(tracklet_truths.values(), key=lambda x: (x.birth_frame_index, x.tracklet_id))
    ]
    stream = FragmentedPeriodStream(
        evidence_level="level_b_real_broadcast",
        dataset="soccernet_gsr_2024_valid",
        match_id=seq_name,
        period=1,
        pitch_length_m=105.0,
        pitch_width_m=68.0,
        fps=fps,
        known_team_vocab=anon_team_vocab,
        team_noise_label="annotated_team_diag" if expose_annotated_team_diag else "no_team_visual_only",
        frames=frames,
    )
    truth = FragmentationGroundTruth(
        dataset="soccernet_gsr_2024_valid",
        match_id=seq_name,
        period=1,
        tracklet_to_entity=tracklet_to_entity,
        tracklet_truths=tracklet_truths,
        birth_order_tracklet_ids=birth_order,
    )
    return stream, truth
