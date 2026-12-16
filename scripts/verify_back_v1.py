#!/usr/bin/env python3
"""Build and independently verify V1 Back-end (Stages 4-6) on a CUDA GPU (e.g. Google Colab).

What this script does:
  1. Detects GPU compute capability and builds `build/stitch` with nvcc
     (`src/*.cu` + `src/v*/*.cu` + `src/test/*.cu` + `src/v*/*.cpp`, pure C++ PPM P6 I/O).
  2. Runs `--unit-test-ransac` for V0 (CPU) and V1 (GPU).
  3. Runs V0 (`--version 0 --front 0`) and V1 back-end (`--version 1 --front 0`)
     in the same session across all 15 pairs (4 sites x 3 res + 3 synthetic, .ppm).
  4. Verifies every pair against V0 via `scripts/compare_result.py` (D3).
  5. Prints the Before-vs-After per-stage Trade-off Table (S4, S5, S6, H2D, D2H)
     needed for VANDAP.md Questions 2 & 3.

Usage on Google Colab:
  python scripts/verify_back_v1.py --runs 5
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import numpy as np

SITES = [
    "site1_outdoor",
    "site2_indoor",
    "site3_building_outdoor",
    "site4_challenging_glass",
]
RESOLUTIONS = ["small", "medium", "large"]


def detect_sm_arch() -> str:
    if not shutil.which("nvidia-smi"):
        return "sm_75"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0].strip()
        major, minor = out.split(".")
        return f"sm_{major}{minor}"
    except Exception:
        return "sm_75"


def run_stitch(exe: str, lp: str, rp: str, out_jpg: str, out_json: str,
               back_ver: int, front_ver: int, runs: int):
    cmd = [
        exe, lp, rp, out_jpg,
        "--version", str(back_ver),
        "--front", str(front_ver),
        "--runs", str(runs),
        "--save-h", out_json,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout)
        print(p.stderr)
        raise RuntimeError(f"Command failed (rc={p.returncode}): {' '.join(cmd)}")
    with open(out_json, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description="Build & verify V1 back-end (Stages 4-6) on CUDA GPU.")
    ap.add_argument("--runs", type=int, default=5, help="Timed runs per pair after 1 warm-up (default 5)")
    ap.add_argument("--arch", default=None, help="Override CUDA arch, e.g. sm_75")
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    if not shutil.which("nvcc"):
        print("Error: nvcc not found! Run this script on a CUDA GPU machine (e.g. Google Colab T4).")
        sys.exit(2)

    os.makedirs("build", exist_ok=True)
    os.makedirs("outputs_ref", exist_ok=True)
    os.makedirs("outputs_v1_back", exist_ok=True)

    exe = "build/stitch"
    arch = args.arch or detect_sm_arch()

    if not args.skip_build:
        cu_files = sorted(
            glob.glob(os.path.join("src", "*.cu"))
            + glob.glob(os.path.join("src", "v*", "*.cu"))
            + glob.glob(os.path.join("src", "test", "*.cu"))
        )
        cpp_files = sorted(
            glob.glob(os.path.join("src", "*.cpp"))
            + glob.glob(os.path.join("src", "v*", "*.cpp"))
            + glob.glob(os.path.join("src", "test", "*.cpp"))
        )
        cmd = [
            "nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-Isrc",
        ] + cu_files + cpp_files + ["-o", exe]
        print("Building:", " ".join(cmd))
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout)
            print(p.stderr)
            sys.exit(1)
        print("Build SUCCESS ->", exe)

    print("\n=== 1. Stage-5 RANSAC Unit Test (V0 CPU vs V1 GPU) ===")
    for flags in [[], ["--version", "1"]]:
        p = subprocess.run([exe, "--unit-test-ransac"] + flags, capture_output=True, text=True, check=True)
        print(" ", p.stdout.strip())

    if not os.path.isfile("dataset/prepared/site1_outdoor/small/left.ppm") and os.path.isfile("scripts/convert_dataset_ppm.py"):
        print("Converting dataset .jpg -> .ppm (P6) via scripts/convert_dataset_ppm.py ...")
        subprocess.run([sys.executable, "scripts/convert_dataset_ppm.py"], check=True)

    pairs = []
    for s in SITES:
        for r in RESOLUTIONS:
            pairs.append((f"{s}_{r}", s, r, f"dataset/prepared/{s}/{r}/left.ppm", f"dataset/prepared/{s}/{r}/right.ppm"))
    for r in RESOLUTIONS:
        pairs.append((f"synthetic_{r}", "synthetic", r, f"dataset/synthetic/{r}/left.ppm", f"dataset/synthetic/{r}/right.ppm"))

    print(f"\n=== 2. End-to-End Parity Verification: V1 Back (--version 1 --front 0) vs V0 ({len(pairs)} pairs, --runs {args.runs}) ===")
    results = []
    all_pass = True
    for name, site, res, lp, rp in pairs:
        ref_ppm = f"outputs_ref/{name}_v0.ppm"
        ref_json = f"outputs_ref/{name}_v0.json"
        v1_ppm = f"outputs_v1_back/{name}_v1b.ppm"
        v1_json = f"outputs_v1_back/{name}_v1b.json"

        d0 = run_stitch(exe, lp, rp, ref_ppm, ref_json, back_ver=0, front_ver=0, runs=args.runs)
        d1 = run_stitch(exe, lp, rp, v1_ppm, v1_json, back_ver=1, front_ver=0, runs=args.runs)

        cmp_p = subprocess.run(
            [sys.executable, "scripts/compare_result.py", ref_json, v1_json, ref_ppm, v1_ppm],
            capture_output=True, text=True,
        )
        ok = (cmp_p.returncode == 0)
        if not ok:
            all_pass = False
        print(f"  {name:<32} | {cmp_p.stdout.strip()}")
        results.append({"name": name, "site": site, "res": res, "v0": d0, "v1_back": d1, "pass": ok})

    # Print Trade-off Table across the 4 dataset sites (successful stitches)
    print("\n=== 3. Back-end Trade-off Summary (V0 CPU vs V1 GPU Back-end, Mean Across Successful Sites) ===")
    gpu_name = results[0]["v1_back"].get("gpu_name", "Unknown GPU")
    print(f"GPU: {gpu_name}")
    hdr = (
        f"{'Res':<8} {'N':>2} | "
        f"{'V0 S4':>7} {'V1 S4':>7} {'SpS4':>6} | "
        f"{'V0 S5':>7} {'V1 S5':>7} {'(Ref)':>6} | "
        f"{'V0 S6':>7} {'V1 S6':>7} {'SpS6':>6} | "
        f"{'H2D':>6} {'D2H':>6} | {'V0 Bk':>7} {'V1 Bk*':>7} {'SpBk':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in RESOLUTIONS:
        sub = [x for x in results if x["site"] != "synthetic" and x["res"] == r and x["v0"]["success"]]
        if not sub:
            continue
        m0_s4 = float(np.mean([x["v0"]["stage4_ms"] for x in sub]))
        m1_s4 = float(np.mean([x["v1_back"]["stage4_ms"] for x in sub]))
        m0_s5 = float(np.mean([x["v0"]["stage5_ms"] for x in sub]))
        m1_s5 = float(np.mean([x["v1_back"]["stage5_ms"] for x in sub]))
        m1_ref = float(np.mean([x["v1_back"]["stage5_cpu_refine_ms"] for x in sub]))
        m0_s6 = float(np.mean([x["v0"]["stage6_ms"] for x in sub]))
        m1_s6 = float(np.mean([x["v1_back"]["stage6_ms"] for x in sub]))
        m1_h2d = float(np.mean([x["v1_back"]["h2d_ms"] for x in sub]))
        m1_d2h = float(np.mean([x["v1_back"]["d2h_ms"] for x in sub]))
        v0_bk = m0_s4 + m0_s5 + m0_s6
        v1_bk_inc_xfer = m1_s4 + m1_s5 + m1_s6 + m1_h2d + m1_d2h
        print(
            f"{r:<8} {len(sub):>2d} | "
            f"{m0_s4:>7.2f} {m1_s4:>7.2f} {m0_s4/max(1e-6,m1_s4):>5.1f}x | "
            f"{m0_s5:>7.2f} {m1_s5:>7.2f} {m1_ref:>6.2f} | "
            f"{m0_s6:>7.2f} {m1_s6:>7.2f} {m0_s6/max(1e-6,m1_s6):>5.1f}x | "
            f"{m1_h2d:>6.2f} {m1_d2h:>6.2f} | "
            f"{v0_bk:>7.2f} {v1_bk_inc_xfer:>7.2f} {v0_bk/max(1e-6,v1_bk_inc_xfer):>5.2f}x"
        )
    print("* V1 Bk* includes S4 + S5 + S6 + H2D + D2H transfer overhead (fair trade-off metric).")

    summary_path = "outputs_v1_back/v1_back_benchmark.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full JSON results to {summary_path}")

    if not all_pass:
        print("\nERROR: One or more pairs failed D3 verification!")
        sys.exit(1)
    print("\nALL 15 PAIRS PASSED V1 BACK-END VERIFICATION!")


if __name__ == "__main__":
    main()
