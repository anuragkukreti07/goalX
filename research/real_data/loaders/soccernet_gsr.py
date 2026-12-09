"""Streaming adapter for SoccerNet COCO-style GSR labels inside valid.zip.

Requires the optional `ijson` package so large annotation arrays never need to
be loaded into RAM in full.
"""

from __future__ import annotations
import csv
import json
from pathlib import Path, PurePosixPath
import zipfile

FIELDS = ["match_id","half","frame_id","timestamp","player_id","role","team",
          "jersey_number","pitch_x_m","pitch_y_m","image_x","image_y",
          "bbox_x1","bbox_y1","bbox_x2","bbox_y2","visibility","annotation_source"]


def _ijson():
    try:
        import ijson
        return ijson
    except ImportError as exc:
        raise RuntimeError("Install ijson in the research environment to stream labels: pip install ijson") from exc


def sequence_paths(zf):
    return sorted(n for n in zf.namelist() if n.endswith("Labels-GameState.json"))


def normalize_sequence(zf, label_path, out_csv, *, calibration_jsonl=None, source="SN-GSR-2024", version="unknown"):
    ijson = _ijson()
    with zf.open(label_path) as stream:
        info = next(ijson.items(stream, "info"))
    with zf.open(label_path) as stream:
        images = {str(img["image_id"]):img for img in ijson.items(stream, "images.item")}
    seq = str(info.get("id", PurePosixPath(label_path).parent.name))
    fps = float(info.get("frame_rate", 25))
    out_csv=Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    counts={"annotations":0,"people":0,"calibration":0,"distinct_ids":set(),"roles":set(),"teams":set(),
            "ids_by_role":{},"records_by_frame":{}}
    cal_file=Path(calibration_jsonl) if calibration_jsonl else out_csv.with_name(out_csv.stem+"_calibration.jsonl")
    with cal_file.open("w",encoding="utf-8") as cal_dst, out_csv.open("w", newline="", encoding="utf-8") as dst:
        writer=csv.DictWriter(dst, fieldnames=FIELDS)
        writer.writeheader()
        with zf.open(label_path) as stream:
            for ann in ijson.items(stream, "annotations.item"):
                kind=ann.get("supercategory")
                if kind == "pitch" or kind == "camera":
                    counts["calibration"] += 1
                    image=images.get(str(ann.get("image_id")),{})
                    try: fid=int(PurePosixPath(image.get("file_name","")).stem)
                    except (TypeError,ValueError): fid=None
                    cal_dst.write(json.dumps({"match_id":seq,"frame_id":fid,
                                              "timestamp":None if fid is None else (fid-1)/fps,
                                              "kind":kind,"annotation":ann},separators=(",",":"),default=float)+"\n")
                    continue
                if kind != "object":
                    continue
                img=images.get(str(ann.get("image_id")), {})
                filename=img.get("file_name", "")
                try: frame=int(PurePosixPath(filename).stem)
                except (TypeError, ValueError): frame=None
                attr=ann.get("attributes") or {}
                b=ann.get("bbox_image") or {}
                pitch=ann.get("bbox_pitch") or {}
                # bottom-middle is the supplied ground-plane contact point.
                px=pitch.get("x_bottom_middle")
                py=pitch.get("y_bottom_middle")
                ix=b.get("x_center")
                iy=(b.get("y", 0)+b.get("h", 0)) if b else None
                ident=ann.get("track_id")
                row={"match_id":seq,"half":info.get("half"),"frame_id":frame,
                     "timestamp":None if frame is None else (frame-1)/fps,
                     "player_id":ident,"role":attr.get("role"),"team":attr.get("team"),
                     "jersey_number":attr.get("jersey"),"pitch_x_m":px,"pitch_y_m":py,
                     "image_x":ix,"image_y":iy,
                     "bbox_x1":b.get("x"),"bbox_y1":b.get("y"),
                     "bbox_x2":None if not b else b.get("x",0)+b.get("w",0),
                     "bbox_y2":None if not b else b.get("y",0)+b.get("h",0),
                     "visibility":None,"annotation_source":f"{source}-v{version}"}
                writer.writerow(row)
                counts["annotations"]+=1
                counts["distinct_ids"].add(str(ident)) if ident is not None else None
                counts["roles"].add(str(attr.get("role")))
                if ident is not None:
                    counts["ids_by_role"].setdefault(str(attr.get("role")),set()).add(str(ident))
                counts["records_by_frame"][frame]=counts["records_by_frame"].get(frame,0)+1
                if attr.get("team") is not None: counts["teams"].add(str(attr["team"]))
                counts["people"]+=1
    role_counts={k:len(v) for k,v in counts["ids_by_role"].items()}
    frame_counts=list(counts["records_by_frame"].values())
    return {**{k:v for k,v in counts.items() if k not in {"distinct_ids","roles","teams","ids_by_role","records_by_frame"}},
            "distinct_ids":len(counts["distinct_ids"]),"roles":sorted(counts["roles"]),
            "teams":sorted(counts["teams"]),"fps":fps,"sequence_id":seq,
            "distinct_ids_by_role":role_counts,"frames_with_person_annotations":len(counts["records_by_frame"]),
            "annotations_per_frame_mean":sum(frame_counts)/len(frame_counts) if frame_counts else None,
            "info":info,"image_count":len(images),"annotation_source":f"{source}-v{version}"}


def normalize_archive(archive, out_dir):
    out_dir=Path(out_dir)
    results=[]
    with zipfile.ZipFile(archive) as zf:
        for label in sequence_paths(zf):
            with zf.open(label) as stream:
                info=next(_ijson().items(stream, "info"))
            version=str(info.get("version","unknown"))
            target=out_dir/(PurePosixPath(label).parent.name+".csv")
            cal_target=out_dir/(PurePosixPath(label).parent.name+"_calibration.jsonl")
            results.append(normalize_sequence(zf,label,target,calibration_jsonl=cal_target,version=version))
    return results


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--archive",required=True);p.add_argument("--out-dir",required=True)
    a=p.parse_args()
    print(json.dumps(normalize_archive(a.archive,a.out_dir),indent=2))
