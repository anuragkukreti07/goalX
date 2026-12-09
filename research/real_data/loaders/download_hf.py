"""Download only the explicitly listed real-data foundation samples."""

from __future__ import annotations
import argparse
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, get_token

SOCCERTRACK_FILES = [
    "videos/117093/117093_panorama_1st_half.mp4",
    "gsr/117093/117093_1st.json",
    "raw/117093/117093_camera_intrinsics.npz",
    "raw/117093/117093_homography.npy",
    "raw/117093/117093_keypoints.json",
    "raw/117093/117093_mapx.npy",
    "raw/117093/117093_mapy.npy",
    "raw/117093/117093_padding_info.csv",
]


def download(repo, revision, files, destination):
    token = get_token()
    api = HfApi()
    info = api.dataset_info(repo, revision=revision, files_metadata=True, token=token)
    by_name = {f.rfilename:f for f in info.siblings}
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    results=[]
    for name in files:
        if name not in by_name:
            raise FileNotFoundError(f"{name} is not in {repo}@{revision}")
        expected = getattr(by_name[name], "size", None)
        path = Path(hf_hub_download(repo_id=repo, filename=name, repo_type="dataset",
                                   revision=revision, local_dir=destination, token=token))
        actual = path.stat().st_size
        if expected is not None and actual != expected:
            raise IOError(f"Size mismatch for {name}: expected {expected}, got {actual}")
        results.append({"repo":repo,"revision":revision,"file":name,"bytes":actual})
        print(f"verified {name}: {actual} bytes", flush=True)
    return results


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["soccertrack-m2", "soccernet-valid"], required=True)
    p.add_argument("--destination", default="data/external")
    a=p.parse_args()
    if a.dataset == "soccertrack-m2":
        download("atomscott/soccertrack-v2", "v1.2", SOCCERTRACK_FILES,
                 Path(a.destination)/"soccertrack-v2"/"v1.2")
    else:
        download("SoccerNet/SN-GSR-2024", "main", ["valid.zip"],
                 Path(a.destination)/"soccernet-gsr-2024")
