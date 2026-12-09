"""Evaluate motion baselines on full-field JSONL trajectories and a moving pitch viewport.

The input must contain complete reference trajectories. This is only a
pitch-space visibility simulation; it does not model a physical lens.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.reconstruct import BASELINES
from evaluation.metrics import displacement_metrics
from visibility.mask import inside_viewport


def _viewport_at(config, frame_id, fps):
    points = config["camera_path"]
    t = frame_id / fps
    before = max((p for p in points if p["time_s"] <= t), key=lambda p:p["time_s"], default=points[0])
    after = min((p for p in points if p["time_s"] >= t), key=lambda p:p["time_s"], default=points[-1])
    if after["time_s"] == before["time_s"]:
        alpha = 0.
    else:
        alpha = (t-before["time_s"])/(after["time_s"]-before["time_s"])
    return {k: before[k] + alpha*(after[k]-before[k]) for k in ("center_x_m", "center_y_m", "width_m", "height_m")}


def evaluate(rows, config):
    fps = float(config["fps"])
    by_player = {}
    by_frame = {}
    for r in rows:
        by_player.setdefault(str(r["player_id"]), []).append(r)
        by_frame.setdefault(int(r["frame_id"]), []).append(r)
    observed = {}
    for frame, frame_rows in by_frame.items():
        view = _viewport_at(config, frame, fps)
        observed[frame] = [r for r in frame_rows if inside_viewport(r["pitch_x_m"], r["pitch_y_m"], **view)]

    results = []
    for pid, truth in by_player.items():
        truth.sort(key=lambda r:int(r["frame_id"]))
        hidden = [not any(str(o["player_id"]) == pid for o in observed.get(int(r["frame_id"]), [])) for r in truth]
        i = 0
        while i < len(truth):
            if not hidden[i]:
                i += 1
                continue
            begin = i
            while i < len(truth) and hidden[i]:
                i += 1
            end = i  # exclusive
            if begin == 0:
                continue
            exit_frame = int(truth[begin-1]["frame_id"])
            history = [r for f in sorted(observed) if f <= exit_frame for r in observed[f] if str(r["player_id"]) == pid]
            if not history:
                continue
            history.sort(key=lambda r:int(r["frame_id"]))
            by_id = {int(r["frame_id"]):r for r in truth[begin:end]}
            for duration in config.get("durations_s", [.5, 1, 2, 3, 5]):
                horizon = max(1, round(duration*fps))
                target = int(truth[begin]["frame_id"]) + horizon - 1
                if target not in by_id:
                    continue
                gt = by_id[target]
                available_frame_rows = observed.get(target, [])
                for name, predictor in BASELINES.items():
                    if name == "role_conditioned_prior":
                        pred = predictor(history, target, fps, available_frame_rows)
                    elif name == "goalx_ghost_tracks":
                        pred = predictor(history, target, fps, pitch_w=105., pitch_h=68.)
                    else:
                        pred = predictor(history, target, fps)
                    if pred is None:
                        continue
                    results.append({"baseline":name, "interval_id":f"{pid}:{exit_frame}:{duration}",
                                    "duration_s":duration, "role":gt.get("role"),
                                    "pan_zoom_condition":config.get("condition", "unspecified"),
                                    "pred_x":pred[0], "pred_y":pred[1],
                                    "true_x":gt["pitch_x_m"], "true_y":gt["pitch_y_m"]})
    summary = {}
    for name in BASELINES:
        all_rows = [r for r in results if r["baseline"] == name]
        summary[name] = {"overall":displacement_metrics(all_rows), "by_duration":{}, "by_role":{}, "by_camera_condition":{}}
        for d in config.get("durations_s", [.5, 1, 2, 3, 5]):
            summary[name]["by_duration"][str(d)] = displacement_metrics([r for r in all_rows if r["duration_s"] == d])
        for role in sorted({r.get("role") for r in all_rows}, key=str):
            summary[name]["by_role"][str(role)] = displacement_metrics([r for r in all_rows if r.get("role") == role])
        for condition in sorted({r["pan_zoom_condition"] for r in all_rows}):
            summary[name]["by_camera_condition"][condition] = displacement_metrics([r for r in all_rows if r["pan_zoom_condition"] == condition])
        trajectory_groups={}
        for r in all_rows:
            key=r["interval_id"].rsplit(":",1)[0]
            trajectory_groups.setdefault(key,[]).append(r)
        speeds=[]; outside=0; points=0
        for seq in trajectory_groups.values():
            seq.sort(key=lambda r:r["duration_s"])
            for a,b in zip(seq,seq[1:]):
                dt=b["duration_s"]-a["duration_s"]
                if dt>0:
                    speeds.append(float(np.hypot(b["pred_x"]-a["pred_x"],b["pred_y"]-a["pred_y"])/dt))
            for r in seq:
                points+=1
                outside += int(not (0 <= r["pred_x"] <= 105 and 0 <= r["pred_y"] <= 68))
        summary[name]["trajectory_plausibility"]={
            "compared_horizon_steps":len(speeds),
            "mean_predicted_speed_mps":float(np.mean(speeds)) if speeds else None,
            "fraction_steps_over_12mps":float(np.mean(np.asarray(speeds)>12)) if speeds else None,
            "fraction_predictions_outside_pitch":outside/points if points else None}
    return {"dataset":config["dataset"], "dataset_version":config["dataset_version"],
            "match_id":config["match_id"], "sequence":config["sequence"],
            "annotation_source":config["annotation_source"], "camera_configuration":config,
            "sampling_rate_fps":fps, "prediction_methods":list(BASELINES),
            "ground_truth_source":"complete input trajectories; evaluation-only",
            "observation_source":"per-frame pitch viewport mask",
            "simulated_visibility_only":True, "metrics":summary}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tracks-jsonl", required=True)
    p.add_argument("--camera-json", required=True)
    p.add_argument("--out", required=True)
    a=p.parse_args()
    with open(a.tracks_jsonl, encoding="utf-8") as f: tracks=[json.loads(line) for line in f if line.strip()]
    config=json.loads(Path(a.camera_json).read_text(encoding="utf-8"))
    report=evaluate(tracks, config)
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
