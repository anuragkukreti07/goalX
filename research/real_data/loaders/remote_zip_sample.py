"""Fetch one small validation sequence from a large public ZIP by HTTP ranges."""

from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from collections import defaultdict
import zipfile
import httpx

URL="https://huggingface.co/datasets/SoccerNet/SN-GSR-2024/resolve/main/valid.zip"


class HttpRangeFile(io.RawIOBase):
    def __init__(self,url,block_size=1024*1024):
        self.url=url;self.block_size=block_size;self.pos=0;self.cache_start=-1;self.cache=b""
        self.client=httpx.Client(follow_redirects=True,timeout=90)
        h=self.client.head(url)
        h.raise_for_status();self.size=int(h.headers["content-length"]);self.etag=h.headers.get("etag")

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=io.SEEK_SET):
        self.pos=offset if whence==io.SEEK_SET else self.pos+offset if whence==io.SEEK_CUR else self.size+offset
        if self.pos<0: raise ValueError("negative seek")
        return self.pos
    def read(self,n=-1):
        if n is None or n<0: n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n<=0:return b""
        chunks=[];remaining=n
        while remaining:
            if not (self.cache_start<=self.pos<self.cache_start+len(self.cache)):
                start=(self.pos//self.block_size)*self.block_size
                end=min(self.size,start+max(self.block_size,remaining))-1
                r=self.client.get(self.url,headers={"Range":f"bytes={start}-{end}"})
                if r.status_code!=206: raise IOError(f"range request returned HTTP {r.status_code}")
                self.cache_start=start;self.cache=r.content
            offset=self.pos-self.cache_start
            take=min(remaining,len(self.cache)-offset)
            if take<=0: raise IOError("empty range response")
            chunks.append(self.cache[offset:offset+take]);self.pos+=take;remaining-=take
        return b"".join(chunks)
    def close(self):
        self.client.close();super().close()


def acquire_sample(out_path, *, sequence=None, seconds=3, stride=5, fps=25, full_label_out=None):
    remote=HttpRangeFile(URL)
    try:
        with zipfile.ZipFile(remote) as src:
            label_paths=[n for n in src.namelist() if n.endswith("Labels-GameState.json")]
            if sequence is None:
                label=sorted(label_paths)[0]
            else:
                label=next(n for n in label_paths if PurePosixPath(n).parent.name==sequence)
            seqdir=PurePosixPath(label).parent
            with src.open(label) as f: data=json.load(f)
            info=data.get("info",{})
            version=str(info.get("version","unknown"))
            if version!="unknown" and tuple(map(int,version.split(".")))<(1,3):
                raise ValueError(f"sequence label version {version} is older than requested v1.3")
            images=[i for i in data.get("images",[]) if i.get("file_name")]
            all_annotations=data.get("annotations",[])
            if full_label_out:
                full_path=Path(full_label_out);full_path.parent.mkdir(parents=True,exist_ok=True)
                full_path.write_text(json.dumps(data,separators=(",",":")),encoding="utf-8")
            all_roles=defaultdict(set); all_bbox=defaultdict(lambda:[0,0]); all_frame_counts=defaultdict(int)
            for a in all_annotations:
                if a.get("supercategory")!="object": continue
                role=str((a.get("attributes") or {}).get("role","unknown"))
                if a.get("track_id") is not None: all_roles[role].add(str(a["track_id"]))
                all_frame_counts[str(a.get("image_id"))]+=1
                all_bbox[role][0]+=1
                all_bbox[role][1]+=int(bool(a.get("bbox_image")))
            selected=[]
            for im in images:
                frame=int(PurePosixPath(im["file_name"]).stem)
                if frame<=seconds*fps and (frame-1)%stride==0:selected.append(im)
            ids={str(i["image_id"]) for i in selected}
            annotations=[a for a in data.get("annotations",[]) if str(a.get("image_id")) in ids]
            sampled={"info":info,"images":selected,"annotations":annotations,
                     "categories":data.get("categories",[])}
            out=Path(out_path);out.parent.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_STORED) as dst:
                dst.writestr(str(seqdir/"Labels-GameState.json"),json.dumps(sampled,separators=(",",":")))
                for im in selected:
                    name=str(seqdir/"img1"/im["file_name"])
                    if name not in src.NameToInfo:
                        matches=[n for n in src.namelist() if n.endswith("/img1/"+im["file_name"]) and str(seqdir) in n]
                        if not matches: raise FileNotFoundError(f"image not in validation archive: {name}")
                        name=matches[0]
                    with src.open(name) as f: dst.writestr(name,f.read())
    finally:
        remote.close()
    h=hashlib.sha256()
    with out.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return {"source_url":URL,"archive_etag":remote.etag,"archive_size_bytes":remote.size,
            "sequence":str(seqdir.name),"annotation_version":version,"frames":len(selected),
            "source_sequence_frames":len(images),"source_sequence_annotation_records":len(all_annotations),
            "source_sequence_labeled_frames":sum(bool(i.get("is_labeled")) for i in images),
            "source_sequence_frames_with_people":sum(bool(i.get("has_labeled_person")) for i in images),
            "source_sequence_unique_track_ids_by_role":{k:len(v) for k,v in all_roles.items()},
            "source_sequence_bbox_image_records_by_role":{k:{"records":v[0],"with_image_box":v[1]} for k,v in all_bbox.items()},
            "source_sequence_mean_objects_per_annotated_frame":sum(all_frame_counts.values())/len(all_frame_counts) if all_frame_counts else None,
            "full_label_bytes":Path(full_label_out).stat().st_size if full_label_out else None,
            "annotations_for_sample_frames":len(annotations),"sample_bytes":out.stat().st_size,
            "sample_sha256":h.hexdigest(),"output":str(out)}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--sequence");p.add_argument("--seconds",type=int,default=3)
    p.add_argument("--stride",type=int,default=5)
    p.add_argument("--full-label-out")
    p.add_argument("--out",default="data/external/soccernet-gsr-2024/validation_sample.zip")
    a=p.parse_args();print(json.dumps(acquire_sample(a.out,sequence=a.sequence,seconds=a.seconds,stride=a.stride,
                                                    full_label_out=a.full_label_out),indent=2))
