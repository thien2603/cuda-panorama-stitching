#!/usr/bin/env python3
"""Compare two binary .feat files produced by `./stitch --dump-features`.

Format (TODO.md 0.3):
  Header: magic="FEAT" (4B), n (int32), width (int32), height (int32)
  Body  : n * Keypoint (<ffffffi = 28B) + n * Descriptor256 (<8I = 32B)

Usage:
  python scripts/compare_features.py ref.feat test.feat [--tol-px 0.5] [--min-kp-pct 99.0]
"""

import argparse
import struct
import sys
import numpy as np


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def load_feat(path: str):
    with open(path, "rb") as f:
        hdr = f.read(16)
        if len(hdr) != 16:
            raise ValueError(f"Truncated header in {path}")
        magic, n, width, height = struct.unpack("<4siii", hdr)
        if magic != b"FEAT" or n < 0:
            raise ValueError(f"Invalid .feat header in {path}: magic={magic!r}, n={n}")

        kp_dtype = np.dtype([
            ("x", "<f4"),
            ("y", "<f4"),
            ("lx", "<f4"),
            ("ly", "<f4"),
            ("score", "<f4"),
            ("angle", "<f4"),
            ("level", "<i4"),
        ])
        kp_bytes = f.read(n * 28)
        if len(kp_bytes) != n * 28:
            raise ValueError(f"Truncated keypoint table in {path}")
        kps = np.frombuffer(kp_bytes, dtype=kp_dtype).copy()

        desc_bytes = f.read(n * 32)
        if len(desc_bytes) != n * 32:
            raise ValueError(f"Truncated descriptor table in {path}")
        descs = np.frombuffer(desc_bytes, dtype="<u4").reshape(n, 8).copy()

    return width, height, kps, descs


def hamming_256(a_u32: np.ndarray, b_u32: np.ndarray) -> np.ndarray:
    xor_bytes = np.bitwise_xor(a_u32, b_u32).view(np.uint8).reshape(-1, 32)
    return _POPCOUNT_LUT[xor_bytes].sum(axis=1)


def compare_features(ref_path: str, test_path: str, tol_px: float = 0.5):
    w_r, h_r, kps_r, desc_r = load_feat(ref_path)
    w_t, h_t, kps_t, desc_t = load_feat(test_path)

    n_ref = len(kps_r)
    n_test = len(kps_t)
    if n_ref == 0 and n_test == 0:
        return {
            "dims_match": (w_r, h_r) == (w_t, h_t),
            "n_ref": 0,
            "n_test": 0,
            "matched": 0,
            "kp_match_pct": 100.0,
            "exact_desc_pct": 100.0,
            "mean_hamming": 0.0,
            "max_hamming": 0,
            "order_exact": True,
        }
    if n_ref == 0 or n_test == 0:
        return {
            "dims_match": (w_r, h_r) == (w_t, h_t),
            "n_ref": n_ref,
            "n_test": n_test,
            "matched": 0,
            "kp_match_pct": 0.0,
            "exact_desc_pct": 0.0,
            "mean_hamming": 256.0,
            "max_hamming": 256,
            "order_exact": False,
        }

    tol2 = tol_px * tol_px
    matched_ref_idx = np.full(n_test, -1, dtype=np.int32)

    levels = np.unique(kps_t["level"])
    for lvl in levels:
        t_idx = np.where(kps_t["level"] == lvl)[0]
        r_idx = np.where(kps_r["level"] == lvl)[0]
        if len(r_idx) == 0:
            continue
        tx = kps_t["x"][t_idx][:, None]
        ty = kps_t["y"][t_idx][:, None]
        rx = kps_r["x"][r_idx][None, :]
        ry = kps_r["y"][r_idx][None, :]
        d2 = (tx - rx) ** 2 + (ty - ry) ** 2
        best_pos = np.argmin(d2, axis=1)
        best_d2 = d2[np.arange(len(t_idx)), best_pos]
        hit = best_d2 <= tol2
        matched_ref_idx[t_idx[hit]] = r_idx[best_pos[hit]]

    hit_mask = matched_ref_idx >= 0
    matched = int(hit_mask.sum())
    kp_match_pct = 100.0 * matched / max(1, n_test)

    if matched > 0:
        h_dists = hamming_256(desc_t[hit_mask], desc_r[matched_ref_idx[hit_mask]])
        exact_desc_pct = 100.0 * float((h_dists == 0).sum()) / matched
        mean_hamming = float(h_dists.mean())
        max_hamming = int(h_dists.max())
    else:
        exact_desc_pct = 0.0
        mean_hamming = 256.0
        max_hamming = 256

    order_exact = (
        n_ref == n_test
        and bool(np.array_equal(kps_r["level"], kps_t["level"]))
        and bool(np.allclose(kps_r["x"], kps_t["x"], atol=tol_px))
        and bool(np.allclose(kps_r["y"], kps_t["y"], atol=tol_px))
    )

    return {
        "dims_match": (w_r, h_r) == (w_t, h_t),
        "n_ref": n_ref,
        "n_test": n_test,
        "matched": matched,
        "kp_match_pct": kp_match_pct,
        "exact_desc_pct": exact_desc_pct,
        "mean_hamming": mean_hamming,
        "max_hamming": max_hamming,
        "order_exact": order_exact,
    }


def main():
    ap = argparse.ArgumentParser(description="Compare reference and test .feat files.")
    ap.add_argument("ref_feat")
    ap.add_argument("test_feat")
    ap.add_argument("--tol-px", type=float, default=0.5)
    ap.add_argument("--min-kp-pct", type=float, default=99.0)
    ap.add_argument("--min-desc-pct", type=float, default=99.0)
    args = ap.parse_args()

    res = compare_features(args.ref_feat, args.test_feat, tol_px=args.tol_px)
    passed = (
        res["dims_match"]
        and res["kp_match_pct"] >= args.min_kp_pct
        and res["exact_desc_pct"] >= args.min_desc_pct
    )
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] n_ref={res['n_ref']} n_test={res['n_test']} | "
        f"kp_match(<= {args.tol_px}px)={res['kp_match_pct']:.2f}% ({res['matched']}/{res['n_test']}) | "
        f"desc_exact={res['exact_desc_pct']:.2f}% | "
        f"mean_hamming={res['mean_hamming']:.3f} (max={res['max_hamming']}) | "
        f"order_exact={res['order_exact']}"
    )
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
