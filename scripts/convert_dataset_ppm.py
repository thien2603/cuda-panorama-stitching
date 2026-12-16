#!/usr/bin/env python3
"""One-time converter: convert dataset/prepared & dataset/synthetic .jpg images to binary PPM (P6).

Usage:
  python scripts/convert_dataset_ppm.py [--force]
"""

import argparse
import glob
import os
import cv2
import numpy as np


def jpg_to_ppm(jpg_path: str, ppm_path: str) -> None:
    data = np.fromfile(jpg_path, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot decode {jpg_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    with open(ppm_path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        f.write(rgb.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert prepared & synthetic dataset .jpg files to binary PPM (P6).")
    ap.add_argument("--force", action="store_true", help="Overwrite existing .ppm files")
    args = ap.parse_args()

    roots = ["dataset/prepared", "dataset/synthetic"]
    jpgs = []
    for r in roots:
        if os.path.isdir(r):
            jpgs.extend(sorted(glob.glob(os.path.join(r, "**", "*.jpg"), recursive=True)))

    if not jpgs:
        print("No .jpg files found under dataset/prepared or dataset/synthetic.")
        return

    converted = 0
    skipped = 0
    for jp in jpgs:
        pp = os.path.splitext(jp)[0] + ".ppm"
        if os.path.isfile(pp) and not args.force:
            skipped += 1
            continue
        jpg_to_ppm(jp, pp)
        converted += 1

    print(f"PPM (P6) dataset ready: converted={converted}, skipped={skipped}, total={len(jpgs)}")


if __name__ == "__main__":
    main()
