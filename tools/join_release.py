#!/usr/bin/env python3
"""Reassemble `best_multitask.pth` from the 16 release parts and verify its SHA-256.

Usage:
    python tools/join_release.py --parts-dir <download-dir> --out best_multitask.pth

The parts are a plain byte split (`best_multitask.pth.part00` ... `.part15`), not an
archive. The expected SHA-256 is fixed in this script.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

EXPECTED_SHA256 = "13d621ab5de9f719dc62f10e61e9e4b5542e0f170d571627362f596095f57e75"
EXPECTED_PARTS = 16
EXPECTED_SIZE = 403_423_907


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts-dir", required=True, help="directory containing best_multitask.pth.part00..15")
    ap.add_argument("--out", default="best_multitask.pth", help="output path")
    args = ap.parse_args()

    parts_dir = Path(args.parts_dir)
    parts = sorted(parts_dir.glob("best_multitask.pth.part*"))
    if len(parts) != EXPECTED_PARTS:
        print(f"error: expected {EXPECTED_PARTS} parts, found {len(parts)} in {parts_dir}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as dst:
        for p in parts:
            with p.open("rb") as src:
                while True:
                    block = src.read(8 * 1024 * 1024)
                    if not block:
                        break
                    dst.write(block)

    size = out.stat().st_size
    digest = sha256(out)
    print(f"wrote {out} ({size:,} bytes)")
    print(f"sha256 {digest}")
    if size != EXPECTED_SIZE or digest != EXPECTED_SHA256:
        print("error: size or SHA-256 mismatch", file=sys.stderr)
        return 1
    print("OK: size and SHA-256 match the v1.0.0 release.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
