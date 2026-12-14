#!/usr/bin/env python3
"""Compare a test stitching result against a V0 reference (TODO.md 0.3 & D3).

Usage:
  python scripts/compare_result.py ref.json test.json ref.jpg test.jpg
         [--corner-thresh <px>] [--min-psnr <dB>]

Default D3 corner-error threshold:
  < 1.0 px for small/medium (width_a <= 1920)
  < 2.0 px for large        (width_a > 1920)
"""

import argparse
import json
import math
import sys
import cv2
import numpy as np


def imread_u(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot decode image: {path}")
    return img


def corner_transfer_error(H_ref: np.ndarray, H_test: np.ndarray, w: int, h: int):
    corners = np.array(
        [[0.0, 0.0, 1.0], [w - 1.0, 0.0, 1.0], [w - 1.0, h - 1.0, 1.0], [0.0, h - 1.0, 1.0]],
        dtype=np.float64,
    ).T
    p_ref = H_ref @ corners
    p_ref /= p_ref[2:3, :]
    p_tst = H_test @ corners
    p_tst /= p_tst[2:3, :]
    errs = np.linalg.norm(p_ref[:2] - p_tst[:2], axis=0)
    return float(errs.mean()), float(errs.max())


def compute_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    h = min(img_a.shape[0], img_b.shape[0])
    w = min(img_a.shape[1], img_b.shape[1])
    diff = img_a[:h, :w].astype(np.float64) - img_b[:h, :w].astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def main():
    ap = argparse.ArgumentParser(description="Compare stitcher JSON & panorama output against V0.")
    ap.add_argument("ref_json")
    ap.add_argument("test_json")
    ap.add_argument("ref_img")
    ap.add_argument("test_img")
    ap.add_argument("--corner-thresh", type=float, default=None, help="Override D3 max/mean corner error threshold (px)")
    ap.add_argument("--min-psnr", type=float, default=35.0, help="Minimum panorama PSNR (dB)")
    args = ap.parse_args()

    with open(args.ref_json, "r", encoding="utf-8") as f:
        ref_d = json.load(f)
    with open(args.test_json, "r", encoding="utf-8") as f:
        tst_d = json.load(f)

    ref_ok = bool(ref_d["success"])
    tst_ok = bool(tst_d["success"])

    # Handle expected failure cases (e.g. site4_challenging_glass/large)
    if not ref_ok and not tst_ok:
        print(
            f"[PASS] Both ref & test safely rejected degenerate pair "
            f"(ref_inliers={ref_d['inliers']}, test_inliers={tst_d['inliers']})"
        )
        sys.exit(0)
    if ref_ok != tst_ok:
        print(
            f"[FAIL] Success mismatch: ref_success={ref_ok} (inliers={ref_d['inliers']}) "
            f"vs test_success={tst_ok} (inliers={tst_d['inliers']})"
        )
        sys.exit(1)

    w_b, h_b = int(ref_d["width_b"]), int(ref_d["height_b"])
    w_a = int(ref_d["width_a"])
    H_ref = np.array(ref_d["H"], dtype=np.float64).reshape(3, 3)
    H_tst = np.array(tst_d["H"], dtype=np.float64).reshape(3, 3)

    mean_err, max_err = corner_transfer_error(H_ref, H_tst, w_b, h_b)
    inl_ref, inl_tst = int(ref_d["inliers"]), int(tst_d["inliers"])
    inl_diff = inl_tst - inl_ref
    inl_pct = 100.0 * abs(inl_diff) / max(1, inl_ref)

    im_ref = imread_u(args.ref_img)
    im_tst = imread_u(args.test_img)
    psnr = compute_psnr(im_ref, im_tst)
    size_delta = (abs(im_tst.shape[1] - im_ref.shape[1]), abs(im_tst.shape[0] - im_ref.shape[0]))

    thresh = args.corner_thresh if args.corner_thresh is not None else (1.0 if w_a <= 1920 else 2.0)
    passed = (mean_err < thresh) and (psnr >= args.min_psnr) and (max(size_delta) <= 4)
    status = "PASS" if passed else "FAIL"
    psnr_str = "inf" if math.isinf(psnr) else f"{psnr:.2f}"
    print(
        f"[{status}] corner_err(mean={mean_err:.4f}px, max={max_err:.4f}px, thresh={thresh:.1f}px) | "
        f"inliers={inl_tst} vs {inl_ref} (delta={inl_diff:+d}, {inl_pct:.1f}%) | "
        f"PSNR={psnr_str}dB | out_delta={size_delta}"
    )
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
