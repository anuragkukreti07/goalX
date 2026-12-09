"""Streaming normalized tracking loader for Week 2 camera simulation and causal baselines.

Reads on-disk v1.0 (25-column) or v1.2 (28-column) canonical `.csv.gz` tracking files
without modifying any raw or normalized source files. Extracts:
- Full 25 Hz ball timeline (for causal synthetic camera simulation ONLY).
- Configurable-rate (default 5 Hz) athlete (`player` + `goalkeeper`) ground-truth tensor
  `(T, N, 2)` and availability mask `(T, N)` (kept strictly on the evaluation side).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import gzip
from pathlib import Path
import numpy as np

from loaders.common_schema import BASE_TRACKING_FIELDS


@dataclass
class PeriodTrackingData:
    dataset: str
    match_id: str
    period: int
    pitch_length_m: float
    pitch_width_m: float
    source_fps: float
    inference_fps: float
    # Full-rate (25 Hz) ball arrays for synthetic camera motion
    ball_frame_ids_full: np.ndarray
    ball_timestamps_full: np.ndarray
    ball_xy_full: np.ndarray
    ball_observed_full: np.ndarray
    # Subsampled inference-rate indices into the 25 Hz camera timeline
    sample_indices_in_full: np.ndarray
    # Inference-rate (5 Hz) athlete ground-truth arrays (evaluation side only!)
    frame_ids: np.ndarray
    timestamps_s: np.ndarray
    entity_ids: list[str]
    entity_types: list[str]
    team_ids: list[str]
    roles: list[str]
    positions_xy: np.ndarray  # (T, N, 2) float64, NaN where unavailable
    gt_available: np.ndarray  # (T, N) bool


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def load_period_tracking(
    tracking_path: str | Path,
    *,
    inference_fps: float = 5.0,
    cache_dir: str | Path | None = None,
) -> PeriodTrackingData:
    """Load one normalized period file into compact camera (25 Hz) and athlete (5 Hz) arrays."""
    tpath = Path(tracking_path)
    match_id = tpath.parent.name
    dataset = tpath.parents[1].name
    period_num = int(tpath.stem.split(".")[0].replace("tracking_p", ""))

    cache_file: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_file = cdir / f"{dataset}__{match_id}__p{period_num}__fps{int(round(inference_fps))}.npz"
        if cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as d:
                return PeriodTrackingData(
                    dataset=str(d["dataset"].item()),
                    match_id=str(d["match_id"].item()),
                    period=int(d["period"].item()),
                    pitch_length_m=float(d["pitch_length_m"].item()),
                    pitch_width_m=float(d["pitch_width_m"].item()),
                    source_fps=float(d["source_fps"].item()),
                    inference_fps=float(d["inference_fps"].item()),
                    ball_frame_ids_full=d["ball_frame_ids_full"],
                    ball_timestamps_full=d["ball_timestamps_full"],
                    ball_xy_full=d["ball_xy_full"],
                    ball_observed_full=d["ball_observed_full"],
                    sample_indices_in_full=d["sample_indices_in_full"],
                    frame_ids=d["frame_ids"],
                    timestamps_s=d["timestamps_s"],
                    entity_ids=d["entity_ids"].tolist(),
                    entity_types=d["entity_types"].tolist(),
                    team_ids=d["team_ids"].tolist(),
                    roles=d["roles"].tolist(),
                    positions_xy=d["positions_xy"],
                    gt_available=d["gt_available"],
                )

    i_fid = BASE_TRACKING_FIELDS.index("frame_id")
    i_ts = BASE_TRACKING_FIELDS.index("timestamp_s")
    i_fps = BASE_TRACKING_FIELDS.index("fps")
    i_eid = BASE_TRACKING_FIELDS.index("entity_id")
    i_et = BASE_TRACKING_FIELDS.index("entity_type")
    i_tid = BASE_TRACKING_FIELDS.index("team_id")
    i_role = BASE_TRACKING_FIELDS.index("role")
    i_xm = BASE_TRACKING_FIELDS.index("x_m")
    i_ym = BASE_TRACKING_FIELDS.index("y_m")
    i_pl = BASE_TRACKING_FIELDS.index("pitch_length_m")
    i_pw = BASE_TRACKING_FIELDS.index("pitch_width_m")
    i_obs = BASE_TRACKING_FIELDS.index("is_observed")

    # Single streaming pass: collect all ball frames + subsampled athlete records
    ball_map: dict[int, tuple[float, float, float, bool]] = {}
    all_frame_ts: dict[int, float] = {}
    athlete_meta: dict[str, tuple[str, str, str]] = {}
    raw_athlete_obs: list[tuple[int, str, float, float]] = []

    pitch_l = 105.0
    pitch_w = 68.0
    source_fps = 25.0
    first_fid: int | None = None
    stride = 5

    with _open_text(tpath) as f:
        reader = csv.reader(f)
        hdr = next(reader, None)
        if hdr is None or len(hdr) < len(BASE_TRACKING_FIELDS):
            raise ValueError(f"Invalid normalized tracking header in {tpath}")

        for row in reader:
            fid = int(row[i_fid])
            ts = float(row[i_ts])
            if first_fid is None:
                first_fid = fid
                pitch_l = float(row[i_pl])
                pitch_w = float(row[i_pw])
                source_fps = float(row[i_fps])
                stride = max(1, int(round(source_fps / inference_fps)))

            if fid not in all_frame_ts:
                all_frame_ts[fid] = ts

            et = row[i_et]
            if et == "ball":
                if row[i_obs] == "true":
                    ball_map[fid] = (ts, float(row[i_xm]), float(row[i_ym]), True)
                else:
                    ball_map[fid] = (ts, float("nan"), float("nan"), False)
            elif et in ("player", "goalkeeper"):
                if ((fid - first_fid) % stride) == 0 and row[i_obs] == "true":
                    eid = row[i_eid]
                    if eid not in athlete_meta:
                        athlete_meta[eid] = (et, row[i_tid], row[i_role])
                    raw_athlete_obs.append((fid, eid, float(row[i_xm]), float(row[i_ym])))

    sorted_fids = sorted(all_frame_ts.keys())
    n_full = len(sorted_fids)
    ball_fids_full = np.asarray(sorted_fids, dtype=np.int64)
    ball_ts_full = np.asarray([all_frame_ts[f] for f in sorted_fids], dtype=np.float64)
    ball_xy_full = np.full((n_full, 2), np.nan, dtype=np.float64)
    ball_obs_full = np.zeros(n_full, dtype=bool)
    for idx, f in enumerate(sorted_fids):
        b = ball_map.get(f)
        if b is not None and b[3]:
            ball_xy_full[idx, 0] = b[1]
            ball_xy_full[idx, 1] = b[2]
            ball_obs_full[idx] = True

    assert first_fid is not None
    sample_indices = np.asarray(
        [idx for idx, f in enumerate(sorted_fids) if ((f - first_fid) % stride) == 0],
        dtype=np.int64,
    )
    fids_sub = ball_fids_full[sample_indices]
    ts_sub = ball_ts_full[sample_indices]
    fid_to_sub_idx = {int(f): idx for idx, f in enumerate(fids_sub)}

    entity_ids = sorted(athlete_meta.keys())
    eid_to_col = {e: idx for idx, e in enumerate(entity_ids)}
    entity_types = [athlete_meta[e][0] for e in entity_ids]
    team_ids = [athlete_meta[e][1] for e in entity_ids]
    roles = [athlete_meta[e][2] for e in entity_ids]

    positions_xy = np.full((len(fids_sub), len(entity_ids), 2), np.nan, dtype=np.float64)
    gt_available = np.zeros((len(fids_sub), len(entity_ids)), dtype=bool)
    for fid, eid, xm, ym in raw_athlete_obs:
        t_i = fid_to_sub_idx.get(fid)
        if t_i is not None:
            e_i = eid_to_col[eid]
            positions_xy[t_i, e_i, 0] = xm
            positions_xy[t_i, e_i, 1] = ym
            gt_available[t_i, e_i] = True

    data = PeriodTrackingData(
        dataset=dataset,
        match_id=match_id,
        period=period_num,
        pitch_length_m=pitch_l,
        pitch_width_m=pitch_w,
        source_fps=source_fps,
        inference_fps=source_fps / stride,
        ball_frame_ids_full=ball_fids_full,
        ball_timestamps_full=ball_ts_full,
        ball_xy_full=ball_xy_full,
        ball_observed_full=ball_obs_full,
        sample_indices_in_full=sample_indices,
        frame_ids=fids_sub,
        timestamps_s=ts_sub,
        entity_ids=entity_ids,
        entity_types=entity_types,
        team_ids=team_ids,
        roles=roles,
        positions_xy=positions_xy,
        gt_available=gt_available,
    )

    if cache_file is not None:
        np.savez_compressed(
            cache_file,
            dataset=np.array(data.dataset),
            match_id=np.array(data.match_id),
            period=np.array(data.period),
            pitch_length_m=np.array(data.pitch_length_m),
            pitch_width_m=np.array(data.pitch_width_m),
            source_fps=np.array(data.source_fps),
            inference_fps=np.array(data.inference_fps),
            ball_frame_ids_full=data.ball_frame_ids_full,
            ball_timestamps_full=data.ball_timestamps_full,
            ball_xy_full=data.ball_xy_full,
            ball_observed_full=data.ball_observed_full,
            sample_indices_in_full=data.sample_indices_in_full,
            frame_ids=data.frame_ids,
            timestamps_s=data.timestamps_s,
            entity_ids=np.array(data.entity_ids),
            entity_types=np.array(data.entity_types),
            team_ids=np.array(data.team_ids),
            roles=np.array(data.roles),
            positions_xy=data.positions_xy,
            gt_available=data.gt_available,
        )

    return data
