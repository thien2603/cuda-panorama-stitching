#!/usr/bin/env python3
"""Colab Test, Benchmark, Profiling & Submission Audit Suite for CSC14120 Final Project.

Implements automated checks against ALL requirements in SUBMISSION_FULL.md:
  1. Environment & GPU detection (prints GPU model, VRAM, CUDA version, SM arch).
  2. Section 1.2  — Dataset audit (3 standard sites + 1 challenging pair x 3 16:9 sizes + synthetic GT).
  3. Section 3/4.1 — Auto-build unified `./stitch` binary from `src/*.cu` + `src/*.cpp` via `nvcc`
                     + CLI flag & error handling + `--unit-test-ransac`.
  4. Section 4.2  — Same-GPU, same-session benchmark (>=5 timed runs after 1 warm-up):
                     - Full pipeline (`--versions 0,1,2,3[,4]`) OR
                     - Hybrid Back-end mode (`--versions 0,1 --front 0`) when S1-S3 are still V0.
                     - Verifies mandatory metrics: per-stage, total kernel, H2D/D2H, E2E avg & min, GPU name.
                     - Verifies strict consistency vs V0 (corner error, inliers, PSNR, safe failure case)
                       and vs synthetic ground-truth H_gt.
                     - Generates Speedup tables (vs V0 and vs V(k-1)), Per-Stage Breakdown of best version,
                       Markdown tables, JSON summary, and matplotlib charts.
  5. Section 4.2  — Optional Nsight Systems (`nsys`) & Nsight Compute (`ncu`) profiling (`--profile`).
  6. Section 5/6  — Submission deliverable audit (`--audit-submission`):
                     Notebook (10 required sections, saved cell outputs, AI declaration, no placeholders),
                     PDF export, README.md (6 required items + YouTube link), slides, clean source check.

Example usages on Google Colab:
  # (A) Test right now while S1-S3 are V0 and S4-S6 are V1 (branch ThieuQuangVinh):
  python scripts/test_colab_final.py --versions 0,1 --front 0 --runs 5

  # (B) Full final benchmark when V0..V4 are ready (+ profiling + charts + submission audit):
  python scripts/test_colab_final.py --versions 0,1,2,3,4 --runs 5 --profile --charts --audit-submission

  # (C) Quick smoke test on Small (720p) only:
  python scripts/test_colab_final.py --versions 0,1 --front 0 --resolutions small --runs 2

  # (D) Audit submission deliverables only (works locally without GPU):
  python scripts/test_colab_final.py --audit-only --notebook Group12_Final.ipynb
"""

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STANDARD_SITES = [
    "site1_outdoor",
    "site2_indoor",
    "site3_building_outdoor",
]
CHALLENGING_SITES = [
    "site4_challenging_glass",
]
ALL_SITES = STANDARD_SITES + CHALLENGING_SITES

RES_DIMS = {
    "small": (1280, 720),
    "medium": (1920, 1080),
    "large": (3840, 2160),
}

REQUIRED_JSON_FIELDS_FULL = [
    "gpu_name",
    "stage1_ms", "stage2_ms", "stage3_ms",
    "stage4_ms", "stage5_ms", "stage6_ms",
    "kernel_ms", "h2d_ms", "d2h_ms", "transfer_ms",
    "e2e_ms", "e2e_min_ms",
    "H", "inliers", "success",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def banner(title: str) -> None:
    print("\n" + "=" * 84)
    print(f" {title}")
    print("=" * 84)


def run_cmd(cmd: List[str], check: bool = False, cwd: Optional[str] = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=check, cwd=cwd)


def imread_u(path: str) -> np.ndarray:
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required to read images for PSNR/dimension checks. Install with `pip install opencv-python-headless`.")
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot decode image: {path}")
    return img


def corner_transfer_error(H_ref: np.ndarray, H_test: np.ndarray, w: int, h: int) -> Tuple[float, float]:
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


def detect_gpu_info() -> Dict[str, str]:
    info = {
        "gpu_name": "CPU-only / No NVIDIA GPU detected",
        "vram_mb": "N/A",
        "driver": "N/A",
        "compute_cap": "N/A",
        "sm_arch": "sm_75",
        "nvcc_version": "N/A",
    }
    if shutil.which("nvidia-smi"):
        p = run_cmd([
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader",
        ])
        if p.returncode == 0 and p.stdout.strip():
            parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                info["gpu_name"] = parts[0]
                info["vram_mb"] = parts[1]
                info["driver"] = parts[2]
                info["compute_cap"] = parts[3]
                if "." in parts[3]:
                    maj, mn = parts[3].split(".", 1)
                    info["sm_arch"] = f"sm_{maj}{mn}"
    if shutil.which("nvcc"):
        p = run_cmd(["nvcc", "--version"])
        if p.returncode == 0:
            m = re.search(r"release\s+([0-9.]+)", p.stdout)
            info["nvcc_version"] = m.group(1) if m else p.stdout.strip().splitlines()[-1]
    return info


# ---------------------------------------------------------------------------
# 1. Dataset Audit (SUBMISSION_FULL.md Section 1.2)
# ---------------------------------------------------------------------------

def audit_dataset(resolutions: List[str]) -> Tuple[bool, List[Dict]]:
    banner("1. DATASET AUDIT (SUBMISSION_FULL.md Section 1.2)")
    ok = True
    pairs: List[Dict] = []

    if not os.path.isdir("dataset/prepared"):
        print("  [FAIL] Missing directory: dataset/prepared")
        print("         Hint: Unzip Group12_Dataset.zip or run `python scripts/prepare_dataset.py`.")
        return False, pairs

    # Ensure binary PPM (P6) inputs exist (auto-convert from .jpg once if needed)
    sample_ppm = os.path.join("dataset", "prepared", ALL_SITES[0], resolutions[0], "left.ppm")
    if not os.path.isfile(sample_ppm) and os.path.isfile(os.path.join("scripts", "convert_dataset_ppm.py")):
        print("  [INFO] Converting dataset .jpg -> .ppm (P6) via scripts/convert_dataset_ppm.py ...")
        cp = run_cmd([sys.executable, os.path.join("scripts", "convert_dataset_ppm.py")])
        if cp.stdout.strip():
            print("  " + cp.stdout.strip().replace("\n", "\n  "))
        if cp.returncode != 0:
            print("  [FAIL] PPM conversion failed:", cp.stderr)
            return False, pairs

    for site in ALL_SITES:
        kind = "challenging" if site in CHALLENGING_SITES else "standard"
        for res in resolutions:
            ew, eh = RES_DIMS[res]
            lp = os.path.join("dataset", "prepared", site, res, "left.ppm")
            rp = os.path.join("dataset", "prepared", site, res, "right.ppm")
            if not (os.path.isfile(lp) and os.path.isfile(rp)):
                print(f"  [FAIL] Missing pair: {site}/{res} ({lp}, {rp})")
                ok = False
                continue
            if cv2 is not None:
                li = imread_u(lp)
                ri = imread_u(rp)
                dim_ok = (li.shape == (eh, ew, 3) and ri.shape == (eh, ew, 3))
                if not dim_ok:
                    print(f"  [FAIL] Wrong dims at {site}/{res}: L={li.shape}, R={ri.shape}, expected {(eh, ew, 3)}")
                    ok = False
            pairs.append({
                "name": f"{site}_{res}",
                "site": site,
                "kind": kind,
                "res": res,
                "left": lp,
                "right": rp,
            })

    # Synthetic pairs with ground truth
    gt_path = os.path.join("dataset", "synthetic", "ground_truth.json")
    has_gt = os.path.isfile(gt_path)
    if has_gt:
        for res in resolutions:
            lp = os.path.join("dataset", "synthetic", res, "left.ppm")
            rp = os.path.join("dataset", "synthetic", res, "right.ppm")
            if os.path.isfile(lp) and os.path.isfile(rp):
                pairs.append({
                    "name": f"synthetic_{res}",
                    "site": "synthetic",
                    "kind": "synthetic",
                    "res": res,
                    "left": lp,
                    "right": rp,
                })
    else:
        print("  [WARN] dataset/synthetic/ground_truth.json not found (skipping synthetic GT check).")

    n_std = len(STANDARD_SITES)
    n_chal = len(CHALLENGING_SITES)
    print(f"  Standard sites    : {n_std} (req >= 3) -> {'PASS' if n_std >= 3 else 'FAIL'}")
    print(f"  Challenging sites : {n_chal} (req >= 1) -> {'PASS' if n_chal >= 1 else 'FAIL'}")
    print(f"  Resolutions tested: {', '.join(f'{r} {RES_DIMS[r][0]}x{RES_DIMS[r][1]}' for r in resolutions)}")
    print(f"  Total image pairs : {len(pairs)} (status: {'PASS' if ok else 'FAIL'})")
    return ok, pairs


# ---------------------------------------------------------------------------
# 2. Build & CLI Check (SUBMISSION_FULL.md Section 3 & 4.1)
# ---------------------------------------------------------------------------

def build_binary(exe_path: str, sm_arch: str, skip_build: bool, cpu_only: bool) -> Tuple[bool, bool]:
    banner("2. BUILD UNIFIED BINARY (`./stitch`) & CLI CHECK (Section 4.1)")
    os.makedirs(os.path.dirname(exe_path) or ".", exist_ok=True)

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

    print(f"  Discovered .cu  files ({len(cu_files)}): {[os.path.relpath(f, 'src') for f in cu_files]}")
    print(f"  Discovered .cpp files ({len(cpp_files)}): {[os.path.relpath(f, 'src') for f in cpp_files]}")

    if not skip_build:
        if not cpu_only and shutil.which("nvcc"):
            cmd = ["nvcc", "-O3", "-std=c++17", f"-arch={sm_arch}", "-Isrc"] + cu_files + cpp_files + ["-o", exe_path]
        elif shutil.which("g++"):
            print("  [WARN] nvcc not found or --cpu-only set -> falling back to g++ (V0 CPU only).")
            test_cu_files = sorted(glob.glob(os.path.join("src", "test", "*.cu")))
            cmd = ["g++", "-O3", "-std=c++17", "-Isrc", "-x", "c++", "src/main.cu"] + test_cu_files + ["-x", "none"] + cpp_files + ["-o", exe_path]
        else:
            print("  [FAIL] Neither nvcc nor g++ is available in PATH!")
            return False, False

        print("  Compile cmd:", " ".join(cmd))
        p = run_cmd(cmd)
        if p.returncode != 0:
            print("  [FAIL] Compilation failed!")
            if p.stdout:
                print(p.stdout)
            if p.stderr:
                print(p.stderr)
            return False, False
        if p.stderr.strip():
            print("  [INFO] Compiler warnings:\n" + p.stderr.strip())
        print(f"  [PASS] Build succeeded -> {exe_path}")
    else:
        if not os.path.isfile(exe_path):
            print(f"  [FAIL] --skip-build specified, but {exe_path} does not exist.")
            return False, False
        print(f"  [INFO] Reusing existing binary -> {exe_path}")

    # Check --help and --front support
    hp = run_cmd([exe_path, "--help"])
    help_text = (hp.stdout or "") + (hp.stderr or "")
    supports_front_flag = ("--front" in help_text)
    print(f"  CLI `--help` exit={hp.returncode} | supports `--front`: {supports_front_flag}")

    # Check invalid args returns non-zero
    ep = run_cmd([exe_path])
    cli_err_ok = (ep.returncode != 0)
    print(f"  CLI no-args guard -> {'PASS' if cli_err_ok else 'FAIL'} (exit={ep.returncode})")

    return cli_err_ok, supports_front_flag


def run_ransac_unit_tests(exe_path: str, versions: List[int]) -> bool:
    banner("3. STAGE-5 RANSAC UNIT TESTS")
    all_ok = True
    for v in versions:
        cmd = [exe_path, "--unit-test-ransac"] + ([] if v == 0 else ["--version", str(v)])
        p = run_cmd(cmd)
        out = (p.stdout or "").strip()
        err = (p.stderr or "").strip()
        if p.returncode == 0:
            print(f"  [PASS] V{v}: {out}")
        else:
            # Older main.cu ignores --version on unit test or version may not implement GPU RANSAC test
            print(f"  [FAIL] V{v} (rc={p.returncode}): {out} {err}")
            all_ok = False
    return all_ok


# ---------------------------------------------------------------------------
# 3. Same-GPU Benchmark & Parity Verification (Section 3 & 4.2)
# ---------------------------------------------------------------------------

def run_single_stitch(
    exe_path: str,
    left_path: str,
    right_path: str,
    out_jpg: str,
    out_json: str,
    version: int,
    front_ver: Optional[int],
    supports_front: bool,
    runs: int,
) -> Dict:
    cmd = [
        exe_path, left_path, right_path, out_jpg,
        "--version", str(version),
        "--runs", str(runs),
        "--save-h", out_json,
    ]
    if supports_front and front_ver is not None:
        cmd.extend(["--front", str(front_ver)])

    p = run_cmd(cmd)
    if p.returncode != 0:
        raise RuntimeError(
            f"Stitch failed (rc={p.returncode}) for V{version} (front={front_ver}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )

    if os.path.isfile(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        m = re.search(r"RESULT_JSON:\s*(\{.*\})", p.stdout)
        if not m:
            raise RuntimeError(f"Could not find RESULT_JSON in output of {' '.join(cmd)}")
        data = json.loads(m.group(1))
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    data["_stdout_has_gpu_name"] = ("Device" in p.stdout)
    return data


def verify_against_v0(
    ref_d: Dict,
    tst_d: Dict,
    ref_jpg: str,
    tst_jpg: str,
    min_psnr: float,
) -> Dict:
    ref_ok = bool(ref_d["success"])
    tst_ok = bool(tst_d["success"])

    if not ref_ok and not tst_ok:
        return {
            "pass": True,
            "kind": "expected_failure_parity",
            "mean_corner_err": 0.0,
            "max_corner_err": 0.0,
            "psnr": float("inf"),
            "inl_ref": int(ref_d["inliers"]),
            "inl_tst": int(tst_d["inliers"]),
            "msg": f"Both safely rejected degenerate pair (inliers {tst_d['inliers']} vs {ref_d['inliers']})",
        }

    if ref_ok != tst_ok:
        return {
            "pass": False,
            "kind": "success_mismatch",
            "mean_corner_err": float("inf"),
            "max_corner_err": float("inf"),
            "psnr": 0.0,
            "inl_ref": int(ref_d["inliers"]),
            "inl_tst": int(tst_d["inliers"]),
            "msg": f"Success mismatch: ref={ref_ok} (inl={ref_d['inliers']}) vs test={tst_ok} (inl={tst_d['inliers']})",
        }

    w_a = int(ref_d["width_a"])
    w_b, h_b = int(ref_d["width_b"]), int(ref_d["height_b"])
    H_ref = np.array(ref_d["H"], dtype=np.float64).reshape(3, 3)
    H_tst = np.array(tst_d["H"], dtype=np.float64).reshape(3, 3)

    mean_err, max_err = corner_transfer_error(H_ref, H_tst, w_b, h_b)
    thresh = 1.0 if w_a <= 1920 else 2.0

    psnr = float("inf")
    size_delta = (0, 0)
    if cv2 is not None and os.path.isfile(ref_jpg) and os.path.isfile(tst_jpg):
        im_ref = imread_u(ref_jpg)
        im_tst = imread_u(tst_jpg)
        psnr = compute_psnr(im_ref, im_tst)
        size_delta = (abs(im_tst.shape[1] - im_ref.shape[1]), abs(im_tst.shape[0] - im_ref.shape[0]))

    passed = (mean_err < thresh) and (psnr >= min_psnr) and (max(size_delta) <= 4)
    psnr_str = "inf" if math.isinf(psnr) else f"{psnr:.2f}"
    msg = (
        f"corner(mean={mean_err:.3f}px, max={max_err:.3f}px, <{thresh:.1f}px) | "
        f"inl={tst_d['inliers']}/{ref_d['inliers']} | PSNR={psnr_str}dB | dSize={size_delta}"
    )
    return {
        "pass": passed,
        "kind": "normal",
        "mean_corner_err": mean_err,
        "max_corner_err": max_err,
        "psnr": psnr,
        "inl_ref": int(ref_d["inliers"]),
        "inl_tst": int(tst_d["inliers"]),
        "msg": msg,
    }


def verify_synthetic_gt(tst_d: Dict, res: str, gt_data: Dict) -> Optional[Tuple[float, float]]:
    if not gt_data or "synthetic" not in gt_data or res not in gt_data["synthetic"]:
        return None
    if not tst_d.get("success", False):
        return (float("inf"), float("inf"))
    entry = gt_data["synthetic"][res]
    H_gt = np.array(entry["H_gt"], dtype=np.float64).reshape(3, 3)
    H_est = np.array(tst_d["H"], dtype=np.float64).reshape(3, 3)
    return corner_transfer_error(H_gt, H_est, int(entry["width"]), int(entry["height"]))


def run_benchmark_suite(
    exe_path: str,
    pairs: List[Dict],
    versions: List[int],
    front_override: Optional[int],
    supports_front: bool,
    runs: int,
    out_dir: str,
    min_psnr: float,
    gpu_info: Dict[str, str],
) -> Tuple[bool, Dict]:
    banner("4. SAME-GPU BENCHMARK & V0 PARITY VERIFICATION (Section 4.2)")
    print(f"  GPU Device      : {gpu_info['gpu_name']} (VRAM: {gpu_info['vram_mb']}, CUDA: {gpu_info['nvcc_version']})")
    print(f"  Versions tested : {['V' + str(v) for v in versions]}")
    if front_override is not None:
        print(f"  Front-end mode  : HYBRID (--front {front_override} forced for GPU versions)")
    else:
        print("  Front-end mode  : FULL PIPELINE (front_ver == back_ver)")
    print(f"  Timed runs      : {runs} (after 1 warm-up) " +
          ("[PASS >= 5]" if runs >= 5 else "[WARN: SUBMISSION_FULL.md Section 4.2 requires >= 5 runs for final report]"))

    gt_data = {}
    gt_path = os.path.join("dataset", "synthetic", "ground_truth.json")
    if os.path.isfile(gt_path):
        with open(gt_path, "r", encoding="utf-8") as f:
            gt_data = json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    for v in versions:
        os.makedirs(os.path.join(out_dir, f"v{v}"), exist_ok=True)

    records: Dict[int, Dict[str, Dict]] = {v: {} for v in versions}
    checks: Dict[int, Dict[str, Dict]] = {v: {} for v in versions if v != 0}
    schema_missing: Dict[int, List[str]] = {}
    all_pass = True

    for v in versions:
        f_ver = 0 if v == 0 else (front_override if front_override is not None else v)
        tag = f"V{v}" if (v == 0 or front_override is None) else f"V{v}(front=V{f_ver})"
        print(f"\n--- Running {tag} on {len(pairs)} pairs ---")
        for p in pairs:
            name = p["name"]
            out_img = os.path.join(out_dir, f"v{v}", f"{name}_v{v}.ppm")
            out_json = os.path.join(out_dir, f"v{v}", f"{name}_v{v}.json")
            data = run_single_stitch(
                exe_path, p["left"], p["right"], out_img, out_json,
                version=v, front_ver=f_ver, supports_front=supports_front, runs=runs,
            )
            records[v][name] = data

            if v not in schema_missing:
                missing = [k for k in REQUIRED_JSON_FIELDS_FULL if k not in data]
                schema_missing[v] = missing

            # Parity check vs V0
            extra = ""
            if v != 0 and 0 in records and name in records[0]:
                ref_img = os.path.join(out_dir, "v0", f"{name}_v0.ppm")
                chk = verify_against_v0(records[0][name], data, ref_img, out_img, min_psnr)
                checks[v][name] = chk
                if not chk["pass"]:
                    all_pass = False
                extra = f" | [{'PASS' if chk['pass'] else 'FAIL'}] {chk['msg']}"
            elif p["site"] == "synthetic":
                gt_err = verify_synthetic_gt(data, p["res"], gt_data)
                if gt_err is not None:
                    extra = f" | GT_err(mean={gt_err[0]:.3f}px, max={gt_err[1]:.3f}px)"

            e2e = data.get("e2e_ms", 0.0)
            kern = data.get("kernel_ms", 0.0)
            xfer = data.get("transfer_ms", data.get("h2d_ms", 0.0) + data.get("d2h_ms", 0.0))
            print(f"  {name:<30} | e2e={e2e:8.2f}ms kern={kern:7.2f}ms xfer={xfer:6.2f}ms{extra}")

    # Check Section 4.2 schema compliance
    print("\n--- Section 4.2 Required Metrics Compliance ---")
    for v, missing in schema_missing.items():
        if not missing:
            print(f"  [PASS] V{v} JSON contains all required timing fields (S1-S6, kernel, H2D, D2H, E2E avg/min, GPU name).")
        else:
            print(f"  [WARN] V{v} JSON missing Section 4.2 fields: {missing}")

    # Explicit failure-case check (Section 1.2 & Section 5.2 item 8)
    fc_name = "site4_challenging_glass_large"
    if 0 in records and fc_name in records[0]:
        fc_statuses = {f"V{v}": bool(records[v][fc_name]["success"]) for v in versions if fc_name in records[v]}
        print(f"  Failure-case ({fc_name}) success flags: {fc_statuses}")

    summary = {
        "timestamp": datetime.now().isoformat(),
        "gpu_info": gpu_info,
        "versions": versions,
        "front_override": front_override,
        "runs": runs,
        "all_parity_pass": all_pass,
        "records": records,
        "checks": checks,
    }
    return all_pass, summary


# ---------------------------------------------------------------------------
# 4. Tables, Markdown Report & Charts (Section 4.2 & 5.2 item 7)
# ---------------------------------------------------------------------------

def generate_tables_and_reports(summary: Dict, resolutions: List[str], out_dir: str, make_charts: bool) -> None:
    banner("5. SPEEDUP & BREAKDOWN TABLES (Ready for Notebook Section 7)")
    gpu_name = summary["gpu_info"]["gpu_name"]
    versions: List[int] = summary["versions"]
    records = summary["records"]
    front_override = summary["front_override"]

    md_lines: List[str] = [
        "# CSC14120 Benchmark Summary",
        "",
        f"- **GPU:** `{gpu_name}` (VRAM: {summary['gpu_info']['vram_mb']}, CUDA: {summary['gpu_info']['nvcc_version']})",
        f"- **Timed runs:** `{summary['runs']}` (after 1 warm-up, disk I/O excluded)",
        f"- **Mode:** `{'HYBRID (front=V' + str(front_override) + ')' if front_override is not None else 'FULL PIPELINE'}`",
        f"- **V0 Parity:** `{'ALL PASS' if summary['all_parity_pass'] else 'HAS FAILURES'}`",
        "",
    ]

    # Helper to aggregate across successful dataset sites (excluding synthetic)
    def site_means(v: int, res: str) -> Optional[Dict[str, float]]:
        sub = []
        for s in ALL_SITES:
            k = f"{s}_{res}"
            if k in records[v] and records[0][k].get("success", False):
                sub.append(records[v][k])
        if not sub:
            return None
        def m(field: str, default: float = 0.0) -> float:
            return float(np.mean([x.get(field, default) for x in sub]))
        s1, s2, s3 = m("stage1_ms"), m("stage2_ms"), m("stage3_ms")
        s4, s5, s6 = m("stage4_ms"), m("stage5_ms"), m("stage6_ms")
        h2d, d2h = m("h2d_ms"), m("d2h_ms")
        xfer = m("transfer_ms", h2d + d2h)
        e2e = m("e2e_ms")
        return {
            "n": len(sub),
            "s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5, "s6": s6,
            "s5_ref": m("stage5_cpu_refine_ms"),
            "kernel": m("kernel_ms"),
            "h2d": h2d, "d2h": d2h, "xfer": xfer,
            "e2e": e2e, "e2e_min": m("e2e_min_ms", e2e),
            "backend_total": s4 + s5 + s6 + (xfer if v > 0 else 0.0),
        }

    agg: Dict[str, Dict[int, Dict[str, float]]] = {}
    for res in resolutions:
        agg[res] = {}
        for v in versions:
            val = site_means(v, res)
            if val is not None:
                agg[res][v] = val

    # --- Table A: End-to-End Speedup (vs V0 and vs Previous Version) ---
    print(f"\n[Table A] End-to-End Performance & Speedup | GPU: {gpu_name}")
    hdr = (
        f"{'Res':<8} {'Ver':<6} | {'E2E Avg':>9} {'E2E Min':>9} {'Kernel':>8} {'H2D+D2H':>8} | "
        f"{'vs V0':>7} {'vs Prev':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    md_lines += [
        f"## Table A — End-to-End Performance & Speedup (GPU: {gpu_name})",
        "",
        "| Resolution | Version | E2E Avg (ms) | E2E Min (ms) | Kernel (ms) | H2D+D2H (ms) | Speedup vs V0 | Speedup vs Prev |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for res in resolutions:
        v0_e2e = agg[res].get(0, {}).get("e2e", 0.0)
        prev_e2e = None
        for v in versions:
            if v not in agg[res]:
                continue
            d = agg[res][v]
            sp_v0 = (v0_e2e / d["e2e"]) if (v0_e2e > 0 and d["e2e"] > 0) else 1.0
            sp_prev = (prev_e2e / d["e2e"]) if (prev_e2e and d["e2e"] > 0) else 1.0
            sp_prev_str = "—" if prev_e2e is None else f"{sp_prev:.2f}x"
            print(
                f"{res:<8} {'V'+str(v):<6} | {d['e2e']:9.2f} {d['e2e_min']:9.2f} "
                f"{d['kernel']:8.2f} {d['xfer']:8.2f} | {sp_v0:6.2f}x {sp_prev_str:>8}"
            )
            md_lines.append(
                f"| {res} ({RES_DIMS[res][0]}x{RES_DIMS[res][1]}) | V{v} | "
                f"{d['e2e']:.2f} | {d['e2e_min']:.2f} | {d['kernel']:.2f} | {d['xfer']:.2f} | "
                f"{sp_v0:.2f}x | {sp_prev_str} |"
            )
            prev_e2e = d["e2e"]

    # --- Table B: Back-End Only Speedup (especially useful when --front 0) ---
    print(f"\n[Table B] Back-End Stages (S4 + S5 + S6 + H2D/D2H) Trade-off | GPU: {gpu_name}")
    bhdr = (
        f"{'Res':<8} {'Ver':<6} | {'S4':>7} {'S5':>7} {'(Ref)':>6} {'S6':>7} {'Xfer':>7} | "
        f"{'BkTot':>8} {'SpBk vs V0':>10}"
    )
    print(bhdr)
    print("-" * len(bhdr))
    md_lines += [
        "",
        f"## Table B — Back-End Stages (S4–S6 + Transfer) Trade-off (GPU: {gpu_name})",
        "",
        "| Resolution | Version | S4 (ms) | S5 (ms) | S5 CPU Refine | S6 (ms) | H2D+D2H (ms) | Back-end Total (ms) | Back-end Speedup vs V0 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for res in resolutions:
        v0_bk = agg[res].get(0, {}).get("backend_total", 0.0)
        for v in versions:
            if v not in agg[res]:
                continue
            d = agg[res][v]
            sp_bk = (v0_bk / d["backend_total"]) if (v0_bk > 0 and d["backend_total"] > 0) else 1.0
            print(
                f"{res:<8} {'V'+str(v):<6} | {d['s4']:7.2f} {d['s5']:7.2f} {d['s5_ref']:6.2f} "
                f"{d['s6']:7.2f} {d['xfer']:7.2f} | {d['backend_total']:8.2f} {sp_bk:9.2f}x"
            )
            md_lines.append(
                f"| {res} | V{v} | {d['s4']:.2f} | {d['s5']:.2f} | {d['s5_ref']:.2f} | "
                f"{d['s6']:.2f} | {d['xfer']:.2f} | {d['backend_total']:.2f} | {sp_bk:.2f}x |"
            )

    # --- Table C: Per-Stage Breakdown of Best Version (Section 5.2 item 7) ---
    best_v = versions[-1]
    print(f"\n[Table C] Per-Stage Breakdown of Latest/Best Version (V{best_v}) | GPU: {gpu_name}")
    chdr = f"{'Res':<8} | {'S1':>12} {'S2':>12} {'S3':>12} {'S4':>12} {'S5':>12} {'S6':>12} {'Xfer':>12}"
    print(chdr)
    print("-" * len(chdr))
    md_lines += [
        "",
        f"## Table C — Per-Stage Breakdown of V{best_v} (GPU: {gpu_name})",
        "",
        "| Resolution | S1 Preproc | S2 Detect | S3 Describe | S4 Match | S5 Homog | S6 Warp/Blend | H2D+D2H |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for res in resolutions:
        if best_v not in agg[res]:
            continue
        d = agg[res][best_v]
        tot = max(1e-6, d["e2e"])
        def fmt(val: float) -> str:
            return f"{val:.1f}({100.0*val/tot:.0f}%)"
        print(
            f"{res:<8} | {fmt(d['s1']):>12} {fmt(d['s2']):>12} {fmt(d['s3']):>12} "
            f"{fmt(d['s4']):>12} {fmt(d['s5']):>12} {fmt(d['s6']):>12} {fmt(d['xfer']):>12}"
        )
        md_lines.append(
            f"| {res} | {d['s1']:.2f}ms ({100*d['s1']/tot:.1f}%) | "
            f"{d['s2']:.2f}ms ({100*d['s2']/tot:.1f}%) | "
            f"{d['s3']:.2f}ms ({100*d['s3']/tot:.1f}%) | "
            f"{d['s4']:.2f}ms ({100*d['s4']/tot:.1f}%) | "
            f"{d['s5']:.2f}ms ({100*d['s5']/tot:.1f}%) | "
            f"{d['s6']:.2f}ms ({100*d['s6']/tot:.1f}%) | "
            f"{d['xfer']:.2f}ms ({100*d['xfer']/tot:.1f}%) |"
        )

    # Save JSON + Markdown
    json_path = os.path.join(out_dir, "benchmark_summary.json")
    md_path = os.path.join(out_dir, "report_tables.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"\n  Saved JSON summary    -> {json_path}")
    print(f"  Saved Markdown tables -> {md_path}")

    # Optional Matplotlib Charts
    if make_charts:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            # Chart 1: Speedup across versions & resolutions
            fig, ax = plt.subplots(figsize=(8, 4.8))
            x = np.arange(len(resolutions))
            gpu_vers = [v for v in versions if v > 0]
            if gpu_vers:
                width = 0.75 / max(1, len(gpu_vers))
                for idx, v in enumerate(gpu_vers):
                    vals = []
                    for res in resolutions:
                        v0_t = agg[res].get(0, {}).get("e2e", 0.0)
                        vt = agg[res].get(v, {}).get("e2e", 0.0)
                        if front_override == 0:
                            v0_t = agg[res].get(0, {}).get("backend_total", 0.0)
                            vt = agg[res].get(v, {}).get("backend_total", 0.0)
                        vals.append(v0_t / vt if vt > 0 else 0.0)
                    ax.bar(x + (idx - (len(gpu_vers) - 1) / 2) * width, vals, width, label=f"V{v}")
                ax.set_xticks(x)
                ax.set_xticklabels([f"{r}\n{RES_DIMS[r][0]}x{RES_DIMS[r][1]}" for r in resolutions])
                ylabel = "Back-End Speedup vs V0 (x)" if front_override == 0 else "End-to-End Speedup vs V0 (x)"
                ax.set_ylabel(ylabel)
                ax.set_title(f"Speedup by Resolution ({gpu_name})")
                ax.grid(axis="y", alpha=0.3)
                ax.legend()
                p1 = os.path.join(out_dir, "speedup_by_resolution.png")
                fig.tight_layout()
                fig.savefig(p1, dpi=150)
                plt.close(fig)
                print(f"  Saved speedup chart   -> {p1}")

            # Chart 2: Per-stage stacked bar of best version
            fig, ax = plt.subplots(figsize=(8, 4.8))
            stage_keys = [("s1", "S1 Preproc"), ("s2", "S2 Detect"), ("s3", "S3 Describe"),
                          ("s4", "S4 Match"), ("s5", "S5 Homog"), ("s6", "S6 Warp/Blend"), ("xfer", "H2D+D2H")]
            bottoms = np.zeros(len(resolutions))
            for key, label in stage_keys:
                vals = np.array([agg[res].get(best_v, {}).get(key, 0.0) for res in resolutions])
                ax.bar(x, vals, bottom=bottoms, label=label)
                bottoms += vals
            ax.set_xticks(x)
            ax.set_xticklabels([f"{r}\n{RES_DIMS[r][0]}x{RES_DIMS[r][1]}" for r in resolutions])
            ax.set_ylabel("Time (ms)")
            ax.set_title(f"Per-Stage Time Breakdown — V{best_v} ({gpu_name})")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(ncol=2, fontsize=8)
            p2 = os.path.join(out_dir, "stage_breakdown.png")
            fig.tight_layout()
            fig.savefig(p2, dpi=150)
            plt.close(fig)
            print(f"  Saved breakdown chart -> {p2}")
        except Exception as exc:
            print(f"  [WARN] Chart generation skipped ({exc})")


# ---------------------------------------------------------------------------
# 5. Optional Nsight Profiling (SUBMISSION_FULL.md Section 4.2)
# ---------------------------------------------------------------------------

def run_profiling(
    exe_path: str,
    versions: List[int],
    front_override: Optional[int],
    supports_front: bool,
    profile_site: str,
    profile_res: str,
    prof_dir: str,
) -> None:
    banner("6. PROFILING EVIDENCE — Nsight Systems (nsys) & Nsight Compute (ncu)")
    os.makedirs(prof_dir, exist_ok=True)
    lp = os.path.join("dataset", "prepared", profile_site, profile_res, "left.ppm")
    rp = os.path.join("dataset", "prepared", profile_site, profile_res, "right.ppm")
    if not (os.path.isfile(lp) and os.path.isfile(rp)):
        print(f"  [WARN] Profiling pair missing: {lp}, {rp}")
        return

    gpu_versions = [v for v in versions if v > 0]
    if not gpu_versions:
        print("  [INFO] No GPU versions selected for profiling.")
        return

    has_nsys = shutil.which("nsys") is not None
    has_ncu = shutil.which("ncu") is not None
    print(f"  nsys available: {has_nsys} | ncu available: {has_ncu}")

    for v in gpu_versions:
        f_ver = front_override if front_override is not None else v
        base_cmd = [
            exe_path, lp, rp, os.path.join(prof_dir, f"tmp_v{v}.ppm"),
            "--version", str(v), "--runs", "1",
        ]
        if supports_front:
            base_cmd.extend(["--front", str(f_ver)])

        if has_nsys:
            out_prefix = os.path.join(prof_dir, f"v{v}_{profile_res}_nsys")
            nsys_cmd = ["nsys", "profile", "--stats=true", "--force-overwrite=true", "-o", out_prefix] + base_cmd
            p = run_cmd(nsys_cmd)
            log_path = out_prefix + ".txt"
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(p.stdout + "\n" + p.stderr)
            status = "PASS" if p.returncode == 0 else f"WARN (rc={p.returncode})"
            print(f"  [{status}] nsys V{v} -> {log_path}")

        if has_ncu:
            ncu_log = os.path.join(prof_dir, f"v{v}_{profile_res}_ncu.txt")
            ncu_cmd = [
                "ncu", "--set", "basic", "--launch-skip", "1", "--launch-count", "12",
            ] + base_cmd
            p = run_cmd(ncu_cmd)
            with open(ncu_log, "w", encoding="utf-8") as f:
                f.write(p.stdout + "\n" + p.stderr)
            if p.returncode == 0:
                print(f"  [PASS] ncu  V{v} -> {ncu_log}")
            else:
                print(f"  [WARN] ncu  V{v} failed (Colab often restricts GPU perf counters; check {ncu_log})")


# ---------------------------------------------------------------------------
# 6. Submission Deliverable Audit (SUBMISSION_FULL.md Section 5 & 6)
# ---------------------------------------------------------------------------

def audit_submission(notebook_path: str) -> bool:
    banner("7. SUBMISSION DELIVERABLES AUDIT (SUBMISSION_FULL.md Section 5 & 6)")
    overall_ok = True

    def record(level: str, msg: str) -> None:
        nonlocal overall_ok
        print(f"  [{level:<4}] {msg}")
        if level == "FAIL":
            overall_ok = False

    # 7.1 Source code versions check (Section 3: V0, V1, and >=2 optimized versions)
    cu_files = sorted(
        os.path.relpath(f, "src")
        for f in glob.glob(os.path.join("src", "*.cu")) + glob.glob(os.path.join("src", "v*", "*.cu"))
    )
    cpp_files = sorted(
        os.path.relpath(f, "src")
        for f in glob.glob(os.path.join("src", "*.cpp")) + glob.glob(os.path.join("src", "v*", "*.cpp"))
    )
    ver_nums = set()
    for fname in cu_files + cpp_files:
        for m in re.finditer(r"(?:^|[\\/])v(\d+)(?:[\\/]|_)", fname, re.IGNORECASE):
            ver_nums.add(int(m.group(1)))
    if {0, 1, 2, 3}.issubset(ver_nums):
        record("PASS", f"Source contains >=4 versions (detected: {sorted('V'+str(x) for x in ver_nums)})")
    else:
        record("WARN", f"SUBMISSION_FULL.md requires >=4 versions (V0, V1, V2, V3+); currently in src/: {sorted('V'+str(x) for x in ver_nums)}")

    # 7.2 README.md check (Section 5.1 item 2)
    if not os.path.isfile("README.md"):
        record("FAIL", "Missing README.md")
    else:
        with open("README.md", "r", encoding="utf-8", errors="ignore") as f:
            readme = f.read()
        readme_checks = {
            "setup/dependencies/CUDA": r"\b(cuda|nvcc|dependencies|setup|cài đặt)\b",
            "compilation commands": r"(nvcc\s+-|g\+\+\s+-|\bcompile\b|biên dịch)",
            "execution commands": r"(\./stitch|--version)",
            "hardware requirements": r"\b(gpu|vram|t4|rtx|hardware|memory)\b|phần cứng",
            "expected outputs": r"(expected output|result_json|\bspeedup\b|kết quả)",
            "YouTube Unlisted link": r"(youtu\.be|youtube\.com)",
        }
        missing_r = [k for k, pat in readme_checks.items() if not re.search(pat, readme, re.IGNORECASE)]
        if not missing_r:
            record("PASS", "README.md covers all 6 required items + YouTube link.")
        else:
            record("WARN", f"README.md missing sections: {', '.join(missing_r)}")

    # 7.3 Notebook check (Section 5.1 item 1 & Section 5.2 & Section 6)
    nb_candidates = [notebook_path] if notebook_path else ["Group12_Final.ipynb", "Group12_Midterm.ipynb"]
    found_nb = next((p for p in nb_candidates if p and os.path.isfile(p)), None)
    if not found_nb:
        record("FAIL", f"Notebook not found (checked: {nb_candidates})")
    else:
        if "midterm" in os.path.basename(found_nb).lower():
            record("WARN", f"Only midterm notebook found ({found_nb}); final deliverable should be renamed (e.g. Group12_Final.ipynb).")
        with open(found_nb, "r", encoding="utf-8") as f:
            nb = json.load(f)
        cells = nb.get("cells", [])
        md_text = "\n".join("".join(c.get("source", [])) for c in cells if c.get("cell_type") == "markdown")
        code_cells = [c for c in cells if c.get("cell_type") == "code" and "".join(c.get("source", [])).strip()]
        empty_out_cells = [i for i, c in enumerate(code_cells) if not c.get("outputs")]

        if not empty_out_cells:
            record("PASS", f"{found_nb}: all {len(code_cells)} code cells have saved outputs.")
        else:
            record("WARN", f"{found_nb}: {len(empty_out_cells)}/{len(code_cells)} code cells have NO saved output (Section 5.2 requires saved outputs).")

        # Check 10 required sections
        sec_patterns = {
            "1. Team info + contribution": r"(team|thành viên|23127143|contribution|đóng góp)",
            "2. Introduction": r"(introduction|giới thiệu|pipeline)",
            "3. Chosen methods": r"(method|phương pháp|orb|fast|brief|ransac)",
            "4. V0 Sequential": r"(v0|sequential|tuần tự)",
            "5. V1 Basic CUDA": r"(v1|basic cuda)",
            "6. V2/V3 Optimized": r"(v2|v3|optimized|bottleneck)",
            "7. Final comparison": r"(comparison|so sánh|speedup)",
            "8. Results gallery + failure": r"(gallery|failure|thất bại|site4)",
            "9. Conclusion": r"(conclusion|kết luận|lessons learned|bài học)",
            "10. References + AI declaration": r"(reference|tài liệu tham khảo).*(ai|chatgpt|claude|gemini|copilot)|(ai|chatgpt|claude|gemini|copilot).*(reference|tài liệu)",
        }
        missing_sec = [
            k for k, pat in sec_patterns.items()
            if not re.search(pat, md_text, re.IGNORECASE | re.DOTALL)
        ]
        if not missing_sec:
            record("PASS", f"{found_nb}: all 10 required sections & AI usage declaration detected.")
        else:
            record("WARN", f"{found_nb}: missing/weak sections -> {', '.join(missing_sec)}")

        # Check placeholders & YouTube link & external citations (verbatim OpenCV FAST-9)
        if re.search(r"<INSERT_|TODO|TBD", md_text):
            record("WARN", f"{found_nb}: still contains placeholder text (<INSERT_.../TODO/TBD).")
        else:
            record("PASS", f"{found_nb}: no placeholder markers found.")

        if re.search(r"(youtu\.be|youtube\.com)", md_text, re.IGNORECASE):
            record("PASS", f"{found_nb}: YouTube presentation video link detected.")
        else:
            record("WARN", f"{found_nb}: missing YouTube presentation video link (Section 5.1 item 4).")

        if re.search(r"(opencv|rosten|fast_score)", md_text, re.IGNORECASE):
            record("PASS", f"{found_nb}: verbatim external FAST-9 source (OpenCV/Rosten) cited (Section 6).")
        else:
            record("WARN", f"{found_nb}: cite OpenCV BSD FAST-9 source (`opencv_fast_cpu.h` / `opencv_fast_cuda.cuh`) in References (Section 6).")

    # 7.4 PDF export & Slides & Forbidden video file check
    pdfs = glob.glob("*.pdf")
    slides = glob.glob("*.pptx") + glob.glob("*slide*.pdf")
    videos = glob.glob("*.mp4") + glob.glob("*.mkv") + glob.glob("*.mov") + glob.glob("*.avi")
    if pdfs:
        record("PASS", f"PDF export(s) found: {pdfs}")
    else:
        record("WARN", "No PDF export of notebook found in repo root (Section 5.1 item 1).")
    if slides:
        record("PASS", f"Presentation slide file(s) found: {slides}")
    else:
        record("WARN", "No presentation slide file (.pptx / *slide*.pdf) found in repo root (Section 5.1 item 3).")
    if videos:
        record("FAIL", f"Video file(s) found in repo ({videos}) — Section 5.1 item 4 forbids uploading video to Moodle! Use YouTube Unlisted link only.")
    else:
        record("PASS", "No large video files in repo (YouTube Unlisted rule respected).")

    # 7.5 Clean source package hygiene check
    junk = [p for p in ["OpenCV_ Feature Matching + Homography to find Objects.html"] if os.path.exists(p)]
    if junk:
        record("WARN", f"Remove temporary reference file(s) before zipping submission package: {junk}")

    return overall_ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_versions(spec: str) -> List[int]:
    vers = sorted({int(x.strip()) for x in spec.split(",") if x.strip() != ""})
    if 0 not in vers:
        vers = [0] + vers
    return vers


def main() -> None:
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(
        description="CSC14120 Final Project — Colab Build, Benchmark, Parity, Profiling & Deliverable Audit Suite"
    )
    ap.add_argument("--versions", default="0,1", help="Comma-separated versions to benchmark, e.g. 0,1 or 0,1,2,3,4 (V0 always included)")
    ap.add_argument("--front", type=int, default=None, help="Force front-end version for GPU runs (e.g. --front 0 to test back-end V1..V4 with V0 front-end)")
    ap.add_argument("--resolutions", default="small,medium,large", help="Comma-separated resolutions: small,medium,large")
    ap.add_argument("--runs", type=int, default=5, help="Timed runs per pair after 1 warm-up (Section 4.2 requires >=5)")
    ap.add_argument("--arch", default=None, help="Override CUDA SM arch (e.g. sm_75); auto-detected if omitted")
    ap.add_argument("--exe", default="build/stitch", help="Path to compiled stitch binary")
    ap.add_argument("--out-dir", default="outputs_colab_test", help="Directory for benchmark outputs, JSON, tables, charts")
    ap.add_argument("--min-psnr", type=float, default=35.0, help="Minimum panorama PSNR vs V0 (dB)")
    ap.add_argument("--skip-build", action="store_true", help="Skip nvcc/g++ compilation and reuse --exe")
    ap.add_argument("--cpu-only", action="store_true", help="Compile with g++ for V0 CPU-only testing")
    ap.add_argument("--profile", action="store_true", help="Run nsys & ncu profiling on representative pair")
    ap.add_argument("--profile-site", default="site1_outdoor", help="Site used for --profile")
    ap.add_argument("--profile-res", default="medium", help="Resolution used for --profile (medium or large)")
    ap.add_argument("--charts", action="store_true", help="Generate matplotlib PNG charts in --out-dir")
    ap.add_argument("--audit-submission", action="store_true", help="Run Section 5/6 submission deliverable audit after benchmark")
    ap.add_argument("--audit-only", action="store_true", help="Skip build/benchmark and only audit dataset + submission deliverables")
    ap.add_argument("--notebook", default="", help="Path to final .ipynb notebook for deliverable audit")
    args = ap.parse_args()

    resolutions = [r.strip() for r in args.resolutions.split(",") if r.strip() in RES_DIMS]
    if not resolutions:
        print("Error: --resolutions must include at least one of small, medium, large")
        sys.exit(2)

    gpu_info = detect_gpu_info()
    sm_arch = args.arch or gpu_info["sm_arch"]

    banner("CSC14120 FINAL PROJECT — COLAB TEST & SUBMISSION VERIFICATION")
    print(f"  Workspace : {ROOT}")
    print(f"  GPU       : {gpu_info['gpu_name']} | VRAM: {gpu_info['vram_mb']} | CC: {gpu_info['compute_cap']} ({sm_arch})")
    print(f"  CUDA nvcc : {gpu_info['nvcc_version']} | Driver: {gpu_info['driver']}")

    ds_ok, pairs = audit_dataset(resolutions)

    if args.audit_only:
        sub_ok = audit_submission(args.notebook)
        sys.exit(0 if (ds_ok and sub_ok) else 1)

    if not ds_ok or not pairs:
        print("\n[ABORT] Dataset audit failed; fix dataset/prepared before running benchmarks.")
        sys.exit(1)

    versions = parse_versions(args.versions)
    if args.cpu_only:
        versions = [0]

    build_ok, supports_front = build_binary(args.exe, sm_arch, args.skip_build, args.cpu_only)
    if not build_ok:
        sys.exit(1)

    if args.front is not None and not supports_front:
        print("  [FAIL] --front was requested, but compiled binary does not support `--front` (checkout branch ThieuQuangVinh or merge M0).")
        sys.exit(1)

    ut_ok = run_ransac_unit_tests(args.exe, versions)
    parity_ok, summary = run_benchmark_suite(
        args.exe, pairs, versions, args.front, supports_front,
        args.runs, args.out_dir, args.min_psnr, gpu_info,
    )
    generate_tables_and_reports(summary, resolutions, args.out_dir, args.charts)

    if args.profile:
        run_profiling(
            args.exe, versions, args.front, supports_front,
            args.profile_site, args.profile_res, "profiling",
        )

    sub_ok = True
    if args.audit_submission:
        sub_ok = audit_submission(args.notebook)

    banner("FINAL TEST VERDICT")
    print(f"  Dataset Audit      : {'PASS' if ds_ok else 'FAIL'}")
    print(f"  Build & CLI Check  : {'PASS' if build_ok else 'FAIL'}")
    print(f"  RANSAC Unit Tests  : {'PASS' if ut_ok else 'FAIL'}")
    print(f"  V0 Parity & Bench  : {'PASS' if parity_ok else 'FAIL'}")
    if args.audit_submission:
        print(f"  Submission Audit   : {'PASS' if sub_ok else 'FAIL'}")

    sys.exit(0 if (ds_ok and build_ok and ut_ok and parity_ok and sub_ok) else 1)


if __name__ == "__main__":
    main()
