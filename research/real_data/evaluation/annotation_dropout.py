"""Evaluate trajectory prediction on real labeled tracks under artificial label dropout.

This is not a camera-visibility or genuine off-screen experiment: target people
remain present in the source frames throughout scored intervals.
"""

from __future__ import annotations
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baselines.reconstruct import BASELINES
from evaluation.metrics import displacement_metrics


def run(rows, *, dataset, version, sequence, fps, annotation_source,
        durations=(.5,1.,2.,3.,5.), sampling_rate=25):
    sampling_rate=int(round(sampling_rate))
    # Coordinate translation keeps metric units and the goalX ghost baseline's bounds.
    # A possible y-axis sign ambiguity is an isometry and does not affect displacement.
    normalized=[]
    for r in rows:
        if r.get("pitch_x_m") in (None,"") or r.get("pitch_y_m") in (None,""): continue
        x=float(r["pitch_x_m"])+52.5; y=float(r["pitch_y_m"])+34.0
        q=dict(r);q["pitch_x_m"]=x;q["pitch_y_m"]=y
        q["frame_id"]=int(r["frame_id"]);q["player_id"]=str(r["player_id"])
        normalized.append(q)
    by_id=defaultdict(list); by_frame=defaultdict(list)
    for r in normalized:
        if r.get("role") not in ("player","goalkeeper","referee"): continue
        by_id[r["player_id"]].append(r);by_frame[r["frame_id"]].append(r)
    for values in by_id.values(): values.sort(key=lambda r:r["frame_id"])
    predictions=[]
    for pid,track in by_id.items():
        # Only uninterrupted annotated runs are scored. A naturally missing label
        # ends the run and cannot be used as hidden-player ground truth.
        runs=[]; current=[]; previous=None
        for r in track:
            if previous is not None and r["frame_id"]!=previous+1:
                if current:runs.append(current)
                current=[]
            current.append(r);previous=r["frame_id"]
        if current:runs.append(current)
        for seq_no,segment in enumerate(runs):
            for duration in durations:
                horizon=max(1,int(round(duration*sampling_rate)))
                begin=max(2,sampling_rate//2)
                last_start=len(segment)-horizon
                if last_start<begin: continue
                available_starts=last_start-begin
                starts=sorted({begin+available_starts//3,
                               begin+(2*available_starts)//3})
                for start_idx in starts:
                    observed_history=segment[:start_idx]
                    start_frame=segment[start_idx]["frame_id"]
                    end_frame=start_frame+horizon-1
                    interval=f"{pid}:{seq_no}:{start_frame}:{duration}"
                    for target_frame in range(start_frame,end_frame+1):
                        gt=segment[target_frame-segment[0]["frame_id"]]
                        available=[r for r in by_frame.get(target_frame,[]) if r["player_id"]!=pid]
                        for name,predictor in BASELINES.items():
                            if name=="role_conditioned_prior": pred=predictor(observed_history,target_frame,sampling_rate,available)
                            elif name=="goalx_ghost_tracks": pred=predictor(observed_history,target_frame,sampling_rate)
                            else: pred=predictor(observed_history,target_frame,sampling_rate)
                            if pred is None:continue
                            predictions.append({"baseline":name,"interval_id":interval,
                                "duration_s":duration,"horizon_s":(target_frame-start_frame+1)/sampling_rate,
                                "role":gt.get("role"),"pred_x":pred[0],"pred_y":pred[1],
                                "true_x":gt["pitch_x_m"],"true_y":gt["pitch_y_m"]})
    metrics={}
    for name in BASELINES:
        values=[r for r in predictions if r["baseline"]==name]
        metrics[name]={"overall":displacement_metrics(values),"by_duration":{},"by_role":{},"by_horizon":{}}
        for d in durations: metrics[name]["by_duration"][str(d)]=displacement_metrics([r for r in values if r["duration_s"]==d])
        for role in sorted({r["role"] for r in values}): metrics[name]["by_role"][role]=displacement_metrics([r for r in values if r["role"]==role])
        for h in sorted({r["horizon_s"] for r in values}): metrics[name]["by_horizon"][str(round(h,3))]=displacement_metrics([r for r in values if r["horizon_s"]==h])
        speeds=[];outside=0
        groups=defaultdict(list)
        for r in values:groups[r["interval_id"]].append(r)
        for seq in groups.values():
            seq.sort(key=lambda r:r["horizon_s"])
            for a,b in zip(seq,seq[1:]):
                dt=b["horizon_s"]-a["horizon_s"]
                if dt>0:speeds.append(math.hypot(b["pred_x"]-a["pred_x"],b["pred_y"]-a["pred_y"])/dt)
            outside+=sum(not (0<=r["pred_x"]<=105 and 0<=r["pred_y"]<=68) for r in seq)
        metrics[name]["trajectory_plausibility"]={"step_count":len(speeds),
            "mean_predicted_speed_mps":sum(speeds)/len(speeds) if speeds else None,
            "fraction_steps_over_12mps":sum(v>12 for v in speeds)/len(speeds) if speeds else None,
            "fraction_predictions_outside_pitch":outside/len(values) if values else None}
    return {"dataset":dataset,"dataset_version":version,"sequence":sequence,
        "annotation_source":annotation_source,"sampling_rate_fps":sampling_rate,
        "prediction_methods":list(BASELINES),"camera_configuration":{"condition":"single moving-camera source; no viewport synthesized"},
        "observation_condition":"artificial per-identity annotation dropout; target remains visible in source video",
        "ground_truth_condition":"actual versioned annotations during contiguous labeled runs",
        "episode_sampling":"up to two deterministic starts per track segment and duration, near one-third and two-thirds",
        "is_genuine_offscreen_evaluation":False,"predictions":len(predictions),"metrics":metrics}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--csv",required=True);p.add_argument("--fps",type=float,default=25)
    p.add_argument("--sequence",required=True);p.add_argument("--out",required=True)
    a=p.parse_args()
    with open(a.csv,encoding="utf-8",newline="") as f:rows=list(csv.DictReader(f))
    result=run(rows,dataset="SoccerNet GSR 2024",version="1.3",sequence=a.sequence,fps=a.fps,
               annotation_source="Labels-GameState.json",sampling_rate=a.fps)
    Path(a.out).write_text(json.dumps(result,indent=2),encoding="utf-8")
