"""Render actual validation images, labels and a metric pitch minimap from valid.zip."""

from __future__ import annotations
import argparse
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loaders.soccernet_gsr import _ijson


def _point(x, y, left, top, width, height):
    return (int(left+(float(x)+52.5)/105*width), int(top+(34-float(y))/68*height))


def render(archive, sequence, out_path, *, seconds=3, stride=5, fps=25):
    ijson=_ijson()
    with zipfile.ZipFile(archive) as zf:
        label=next(n for n in zf.namelist() if n.endswith("Labels-GameState.json") and PurePosixPath(n).parent.name==sequence)
        with zf.open(label) as stream:
            info=next(ijson.items(stream,"info"))
        with zf.open(label) as stream:
            images=list(ijson.items(stream,"images.item"))
        frame_to_img={int(PurePosixPath(i["file_name"]).stem):i for i in images
                      if int(PurePosixPath(i["file_name"]).stem)<=seconds*fps and
                      (int(PurePosixPath(i["file_name"]).stem)-1)%stride==0}
        selected={str(i["image_id"]):i for i in frame_to_img.values()}
        anns={key:[] for key in selected}
        with zf.open(label) as stream:
            for a in ijson.items(stream,"annotations.item"):
                key=str(a.get("image_id"))
                if key in anns and a.get("supercategory")=="object": anns[key].append(a)

        seq_dir=PurePosixPath(label).parent
        out=Path(out_path); out.parent.mkdir(parents=True,exist_ok=True)
        writer=None
        for frame_no,imgmeta in sorted(frame_to_img.items()):
            img_name=str(seq_dir/"img1"/imgmeta["file_name"])
            raw=np.frombuffer(zf.read(img_name),np.uint8)
            frame=cv2.imdecode(raw,cv2.IMREAD_COLOR)
            if frame is None: continue
            h,w=frame.shape[:2]
            if writer is None:
                writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*"mp4v"),fps/stride,(w+340,h))
            panel=np.full((h,340,3),(28,32,38),dtype=np.uint8)
            cv2.putText(panel,"Ground-truth minimap",(12,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),1,cv2.LINE_AA)
            cv2.putText(panel,"x: pitch length; y: pitch width",(12,42),cv2.FONT_HERSHEY_SIMPLEX,.34,(190,190,190),1,cv2.LINE_AA)
            x0,y0,pw,ph=15,55,310,int(310*68/105)
            cv2.rectangle(panel,(x0,y0),(x0+pw,y0+ph),(35,105,35),-1)
            cv2.rectangle(panel,(x0,y0),(x0+pw,y0+ph),(240,240,240),1)
            cv2.line(panel,(x0+pw//2,y0),(x0+pw//2,y0+ph),(240,240,240),1)
            cv2.ellipse(panel,(x0+pw//2,y0+ph//2),(int(pw*9.15/105),int(ph*9.15/68)),0,0,360,(240,240,240),1)
            entries=anns.get(str(imgmeta["image_id"]),[])
            people=[]
            for a in entries:
                attr=a.get("attributes") or {}; b=a.get("bbox_image") or {}; p=a.get("bbox_pitch") or {}
                role=attr.get("role","unknown"); team=attr.get("team")
                color=((75,145,245) if team=="left" else (65,205,85) if team=="right"
                       else (40,210,245) if role=="referee" else (235,235,235) if role=="ball" else (160,160,160))
                px,py=p.get("x_bottom_middle"),p.get("y_bottom_middle")
                if px is not None and py is not None:
                    loc=_point(px,py,x0,y0,pw,ph)
                    cv2.circle(panel,loc,5,color,-1,cv2.LINE_AA)
                    cv2.putText(panel,str(a.get("track_id","?")),(loc[0]+5,loc[1]-4),cv2.FONT_HERSHEY_SIMPLEX,.32,(255,255,255),1,cv2.LINE_AA)
                if b:
                    x,y,bw,bh=[int(b.get(k,0)) for k in ("x","y","w","h")]
                    cv2.rectangle(frame,(x,y),(x+bw,y+bh),color,2)
                    cv2.putText(frame,f"{a.get('track_id','?')} {role}",(x,y-4),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                people.append(a)
            t=(frame_no-1)/fps
            cv2.putText(frame,f"{sequence}  {t:0.2f}s",(20,34),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
            persons=sum((a.get("attributes") or {}).get("role")!="ball" for a in people)
            balls=len(people)-persons
            cv2.putText(panel,f"Annotated persons: {persons}  ball: {balls}",(12,y0+ph+28),cv2.FONT_HERSHEY_SIMPLEX,.44,(240,240,240),1,cv2.LINE_AA)
            legend=[("left",(75,145,245)),("right",(65,205,85)),("referee",(40,210,245)),("ball",(235,235,235))]
            for j,(label,color) in enumerate(legend):
                lx=x0+(j%2)*150;ly=y0+ph+52+(j//2)*22
                cv2.circle(panel,(lx+6,ly-4),5,color,-1,cv2.LINE_AA)
                cv2.putText(panel,label,(lx+18,ly),cv2.FONT_HERSHEY_SIMPLEX,.38,(220,220,220),1,cv2.LINE_AA)
            cv2.putText(panel,"Unlisted means unavailable in labels;",(12,y0+ph+105),cv2.FONT_HERSHEY_SIMPLEX,.36,(190,190,190),1,cv2.LINE_AA)
            cv2.putText(panel,"not confirmed off-camera ground truth.",(12,y0+ph+123),cv2.FONT_HERSHEY_SIMPLEX,.36,(190,190,190),1,cv2.LINE_AA)
            writer.write(np.hstack([frame,panel]))
        if writer: writer.release()
    return {"sequence":sequence,"output":str(out_path),"frames":len(frame_to_img),
            "fps":fps/stride,"label_version":info.get("version"),"info":info}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--archive",required=True);p.add_argument("--sequence",required=True)
    p.add_argument("--out",default="data/external/soccernet-gsr-2024/validation-sample.mp4")
    p.add_argument("--seconds",type=int,default=3);p.add_argument("--stride",type=int,default=5)
    a=p.parse_args();print(json.dumps(render(a.archive,a.sequence,a.out,seconds=a.seconds,stride=a.stride),indent=2))
