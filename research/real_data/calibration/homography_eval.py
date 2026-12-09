"""Compare static and frame-specific homographies on held-out ground contacts."""

from __future__ import annotations
import argparse
import json
import csv
from pathlib import Path
import numpy as np
import cv2


def project(H, points):
    p=np.asarray(points,dtype=np.float64).reshape(-1,1,2)
    q=cv2.perspectiveTransform(p,H).reshape(-1,2)
    return q


def error_summary(pred, truth):
    e=np.linalg.norm(np.asarray(pred)-np.asarray(truth),axis=1)
    return {"count":int(e.size),"mean_m":float(np.mean(e)),"median_m":float(np.median(e)),
            "p95_m":float(np.percentile(e,95)),"max_m":float(np.max(e))}


def evaluate(reference, static_H=None, frame_H=None, goalx_H=None, goalx_pixels_per_m=10.):
    """Reference rows need image_xy and pitch_xy_m; fit points and score held-out rows."""
    rows=sorted(reference,key=lambda r:int(r["frame_id"]))
    if len(rows)<8: raise ValueError("Need >=8 reference points for train/held-out comparison")
    # Deterministic spatially distributed split, independent of method outputs.
    hold=np.arange(len(rows))%5==0
    train=~hold
    src=np.asarray([r["image_xy"] for r in rows],float)
    dst=np.asarray([r["pitch_xy_m"] for r in rows],float)
    if train.sum()<4 or hold.sum()<1: raise ValueError("Insufficient split")
    estimated,_=cv2.findHomography(src[train],dst[train],method=0)
    if estimated is None: raise ValueError("Homography fit failed")
    truth=dst[hold]; image=src[hold]
    result={"estimated_static":error_summary(project(estimated,image),truth)}
    if static_H is not None:
        result["provided_static"] = error_summary(project(np.asarray(static_H,float),image),truth)
    if frame_H:
        pred=[]; actual=[]
        for row in np.asarray(rows,dtype=object)[hold]:
            H=frame_H.get(int(row["frame_id"]))
            if H is not None:
                pred.extend(project(np.asarray(H,float),[row["image_xy"]]))
                actual.append(row["pitch_xy_m"])
        if actual: result["provided_frame_dependent"] = error_summary(pred,actual)
    if goalx_H is not None:
        p=project(np.asarray(goalx_H,float),image)/goalx_pixels_per_m
        result["goalx_static_canvas_H"] = error_summary(p,truth)
    return result


def load_static(path):
    path=Path(path)
    if path.suffix.lower()==".npz":
        with np.load(path) as data:
            key="H" if "H" in data else "homography" if "homography" in data else None
            if key is None: raise ValueError(f"no H/homography matrix in {path}")
            return data[key]
    return np.load(path)


def load_dynamic_csv(path):
    result={}
    with open(path,encoding="utf-8",newline="") as f:
        reader=csv.DictReader(f)
        for row in reader:
            fid=int(row["frame_id"])
            cols=[k for k in row if k!="frame_id"][:9]
            result[fid]=np.asarray([float(row[k]) for k in cols]).reshape(3,3)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--reference-jsonl",required=True);p.add_argument("--out",required=True)
    p.add_argument("--static-h",help="image-to-pitch H (.npy/.npz)")
    p.add_argument("--goalx-h",help="goalX image-to-canvas H (.npy/.npz)")
    p.add_argument("--frame-h-csv",help="frame_id plus nine image-to-pitch H elements")
    a=p.parse_args()
    with open(a.reference_jsonl,encoding="utf-8") as f: rows=[json.loads(x) for x in f if x.strip()]
    result=evaluate(rows,static_H=load_static(a.static_h) if a.static_h else None,
                    frame_H=load_dynamic_csv(a.frame_h_csv) if a.frame_h_csv else None,
                    goalx_H=load_static(a.goalx_h) if a.goalx_h else None)
    with open(a.out,"w",encoding="utf-8") as f:json.dump(result,f,indent=2)
