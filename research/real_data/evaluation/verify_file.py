"""Verify an acquired file against Hub byte metadata and an optional SHA-256."""

from __future__ import annotations
import argparse
import hashlib
from pathlib import Path


def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("path");p.add_argument("--expected-bytes",type=int)
    p.add_argument("--sha256");a=p.parse_args();path=Path(a.path)
    size=path.stat().st_size
    if a.expected_bytes is not None and size!=a.expected_bytes: raise SystemExit(f"size mismatch: {size} != {a.expected_bytes}")
    digest=sha256(path)
    if a.sha256 and digest.lower()!=a.sha256.lower(): raise SystemExit(f"sha256 mismatch: {digest}")
    print(f"bytes={size} sha256={digest}")
