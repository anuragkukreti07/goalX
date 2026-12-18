"""Streaming adapter for the COCO-style SoccerTrack v2 release files."""

from __future__ import annotations
import csv
import json
from pathlib import Path, PurePosixPath
import zipfile
from .coordinates import soccertrack_to_goalx
from .soccernet_gsr import FIELDS, _ijson


def normalize_gsr(path, out_csv, *, x_toward_right, y_toward_near_touchline,
                  fps=25., match_id="117093", half="1st", version="v1.2"):
    """Normalize actual COCO-style annotations; axis flags require calibration proof."""
    ijson=_ijson()
    with open(path,"rb") as src:
        try: info=next(ijson.items(src,"info"))
        except StopIteration: info={}
    with open(path,"rb") as src:
        images={str(i["image_id"]):i for i in ijson.items(src,"images.item")}
    out_csv=Path(out_csv);out_csv.parent.mkdir(parents=True,exist_ok=True)
    ids=set();roles=set();teams=set();frames=set();counts={"records":0,"without_image_box":0}
    with out_csv.open("w",newline="",encoding="utf-8") as dst:
        writer=csv.DictWriter(dst,fieldnames=FIELDS);writer.writeheader()
        with open(path,"rb") as src:
            for ann in ijson.items(src,"annotations.item"):
                if ann.get("supercategory") != "object": continue
                img=images.get(str(ann.get("image_id")),{})
                try: frame=int(PurePosixPath(img.get("file_name","")).stem)-1
                except (TypeError,ValueError): frame=None
                attr=ann.get("attributes") or {}; b=ann.get("bbox_image") or {}; p=ann.get("bbox_pitch") or {}
                sx=p.get("x_bottom_middle",p.get("x")); sy=p.get("y_bottom_middle",p.get("y"))
                if sx is None or sy is None: px=py=None
                else:
                    pxv,pyv=soccertrack_to_goalx(sx,sy,x_toward_right=x_toward_right,
                                                  y_toward_near_touchline=y_toward_near_touchline)
                    px,py=float(pxv),float(pyv)
                ix=b.get("x_center") if b else None
                iy=(b.get("y",0)+b.get("h",0)) if b else None
                track_id=ann.get("track_id")
                player_id=ann.get("player_id")
                if player_id is None and track_id is not None: player_id=f"{match_id}_{half}_{track_id}"
                row={"match_id":match_id,"half":half,"frame_id":frame,
                     "timestamp":None if frame is None else frame/fps,"player_id":player_id,
                     "role":attr.get("role"),"team":attr.get("team"),"jersey_number":attr.get("jersey"),
                     "pitch_x_m":px,"pitch_y_m":py,"image_x":ix,"image_y":iy,
                     "bbox_x1":b.get("x"),"bbox_y1":b.get("y"),
                     "bbox_x2":None if not b else b.get("x",0)+b.get("w",0),
                     "bbox_y2":None if not b else b.get("y",0)+b.get("h",0),
                     "visibility":None,"annotation_source":f"SoccerTrack-v2-{version}"}
                writer.writerow(row);counts["records"]+=1
                if frame is not None: frames.add(frame)
                if not b: counts["without_image_box"]+=1
                if player_id is not None: ids.add(str(player_id))
                if attr.get("role") is not None: roles.add(attr["role"])
                if attr.get("team") is not None: teams.add(attr["team"])
    return {**counts,"distinct_ids":len(ids),"roles":sorted(roles),"teams":sorted(teams),
            "annotated_frames":len(frames),"frame_min":min(frames) if frames else None,
            "frame_max":max(frames) if frames else None,"info":info,
            "coordinate_transform":{"x_toward_right":x_toward_right,
                                     "y_toward_near_touchline":y_toward_near_touchline}}


def extract_calibration_files(repo_root, match_id="117093"):
    """Return only documented calibration paths; never request raw tracking exports."""
    root=Path(repo_root)/"raw"/match_id
    return {name:root/f"{match_id}_{name}" for name in (
        "camera_intrinsics.npz","homography.npy","keypoints.json","mapx.npy","mapy.npy","padding_info.csv")}
