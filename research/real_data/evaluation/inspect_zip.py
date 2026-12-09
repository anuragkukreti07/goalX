"""List relevant validation members and version labels without extracting archive."""

from __future__ import annotations
import argparse
import json
import zipfile


def inspect(path):
    with zipfile.ZipFile(path) as zf:
        files = [i for i in zf.infolist() if not i.is_dir()]
        print(f"members={len(files)} total_uncompressed={sum(x.file_size for x in files)}")
        for item in files:
            name = item.filename
            if "Labels-GameState.json" in name or name.lower().endswith(".mp4"):
                print(f"{item.file_size}\t{name}")
                if "Labels-GameState.json" in name:
                    with zf.open(item) as stream:
                        obj = json.load(stream)
                    print("version=", obj.get("info", {}).get("version"))
                    print("top_level=", sorted(obj.keys()))
                    print("frames=", len(obj.get("images", [])), "annotations=", len(obj.get("annotations", [])))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive")
    inspect(p.parse_args().archive)
