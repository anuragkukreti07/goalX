"""Wrap one full SoccerNet label file in its original sequence ZIP path."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED


def package_label(source, out, sequence):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(out,"w",ZIP_STORED) as zf:
        zf.write(source,f"{sequence}/Labels-GameState.json")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--out",required=True)
    p.add_argument("--sequence",required=True);a=p.parse_args()
    print(package_label(a.input,a.out,a.sequence))
