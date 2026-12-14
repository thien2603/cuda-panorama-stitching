#!/usr/bin/env python3
"""Dump V0 reference FeatureSets (.feat) and results (.json + .jpg) for P2-2.

Generates:
  - feats/<pair>_v0_A.feat, feats/<pair>_v0_B.feat
  - outputs_ref/<pair>_v0.json, outputs_ref/<pair>_v0.jpg
for all 4 dataset sites x 3 resolutions + synthetic (small/medium/large).
"""

import argparse
import os
import platform
import subprocess
import sys

SITES = [
    "site1_outdoor",
    "site2_indoor",
    "site3_building_outdoor",
    "site4_challenging_glass",
]
RESOLUTIONS = ["small", "medium", "large"]


def main():
    ap = argparse.ArgumentParser(description="Dump V0 reference features and outputs.")
    ap.add_argument("--exe", default=None, help="Path to stitch executable")
    ap.add_argument("--runs", type=int, default=1, help="Timed runs per pair (default 1 for fast dump)")
    args = ap.parse_args()

    exe = args.exe or os.path.join("build", "stitch.exe" if platform.system() == "Windows" else "stitch")
    if not os.path.isfile(exe):
        raise FileNotFoundError(f"Executable not found: {exe}")

    os.makedirs("feats", exist_ok=True)
    os.makedirs("outputs_ref", exist_ok=True)

    pairs = []
    for s in SITES:
        for r in RESOLUTIONS:
            pairs.append((f"{s}_{r}", f"dataset/prepared/{s}/{r}/left.jpg", f"dataset/prepared/{s}/{r}/right.jpg"))
    for r in RESOLUTIONS:
        pairs.append((f"synthetic_{r}", f"dataset/synthetic/{r}/left.jpg", f"dataset/synthetic/{r}/right.jpg"))

    print(f"Dumping V0 references for {len(pairs)} pairs using {exe} (--runs {args.runs})...")
    for name, lp, rp in pairs:
        feat_prefix = f"feats/{name}_v0"
        out_jpg = f"outputs_ref/{name}_v0.jpg"
        out_json = f"outputs_ref/{name}_v0.json"
        cmd = [
            exe, lp, rp, out_jpg,
            "--version", "0", "--front", "0",
            "--runs", str(args.runs),
            "--save-h", out_json,
            "--dump-features", feat_prefix,
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        feat_line = next((ln for ln in p.stdout.splitlines() if ln.startswith("Features :")), "")
        e2e_line = next((ln for ln in p.stdout.splitlines() if "End-to-End" in ln), "")
        print(f"  [OK] {name:<32} | {feat_line} | {e2e_line.strip()}")

    print(f"\nDone! Wrote {len(pairs)*2} .feat files to feats/ and {len(pairs)*2} ref files to outputs_ref/.")


if __name__ == "__main__":
    main()
