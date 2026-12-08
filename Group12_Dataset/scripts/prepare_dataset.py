#!/usr/bin/env python3
"""Prepare 16:9 multi-resolution image pairs (Small/Medium/Large) and
synthetic ground-truth pairs for the CSC14120 Midterm Panorama Stitching project.

Raw inputs in dataset/:
  - outdoor.jpg, indoor.jpg, building_outdoor.jpg: single 1280x960 photos ->
    calibrated overlapping left/right pairs (~42% overlap with rotation & perspective).
  - building_indoor.jpg, building_indoor_2.jpg: real dual-shot pair through glass ->
    challenging pair (reflections, ~1.25x zoom, repetitive facade, moving cars).
  - Synthetic ground-truth pair: derived analytically from outdoor.jpg with known
    projective H_gt (zero artificial border padding) for Section 3.5 Correctness.
"""

import json
import os
import cv2
import numpy as np

RESOLUTIONS = {
    "small": (1280, 720),
    "medium": (1920, 1080),
    "large": (3840, 2160),
}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
DATASET_DIR = os.path.join(ROOT_DIR, "dataset")
PREPARED_DIR = os.path.join(DATASET_DIR, "prepared")
SYNTH_DIR = os.path.join(DATASET_DIR, "synthetic")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def imread_unicode(path: str) -> np.ndarray:
    """Read image safely even when path contains non-ASCII Unicode characters on Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to decode image: {path}")
    return img


def imwrite_unicode(path: str, img: np.ndarray, quality: int = 95) -> None:
    """Write JPEG safely even when path contains non-ASCII Unicode characters on Windows."""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"Failed to encode image: {path}")
    buf.tofile(path)


def save_multi_res(left_base: np.ndarray, right_base: np.ndarray, out_root: str) -> None:
    """Save left/right pair at small (1280x720), medium (1920x1080), large (3840x2160)."""
    for res_name, (w, h) in RESOLUTIONS.items():
        res_dir = os.path.join(out_root, res_name)
        ensure_dir(res_dir)
        interp_l = cv2.INTER_AREA if left_base.shape[1] >= w else cv2.INTER_CUBIC
        interp_r = cv2.INTER_AREA if right_base.shape[1] >= w else cv2.INTER_CUBIC
        left_r = cv2.resize(left_base, (w, h), interpolation=interp_l)
        right_r = cv2.resize(right_base, (w, h), interpolation=interp_r)
        imwrite_unicode(os.path.join(res_dir, "left.jpg"), left_r, 95)
        imwrite_unicode(os.path.join(res_dir, "right.jpg"), right_r, 95)


def make_projective_pair_from_single(
    src_img: np.ndarray,
    y_top: int,
    crop_w: int,
    crop_h: int,
    x_left: int,
    x_right: int,
    angle_deg: float,
    scale: float,
    persp_x: float,
    persp_y: float,
    brightness_gain: float = 1.0,
    noise_sigma: float = 0.0,
    seed: int = 42,
):
    """Extract two valid 16:9 views inside src_img with exact known ground-truth H_gt
    mapping right_view -> left_view (at base crop_w x crop_h coordinates).
    """
    src_h, src_w = src_img.shape[:2]
    assert 0 <= x_left and x_left + crop_w <= src_w
    assert 0 <= y_top and y_top + crop_h <= src_h

    # Left view: pure translation/crop from src_img
    # p_src = T_left * p_left
    T_left = np.array([
        [1.0, 0.0, float(x_left)],
        [0.0, 1.0, float(y_top)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    left_base = src_img[y_top : y_top + crop_h, x_left : x_left + crop_w].copy()

    # Right view: centered around (x_right + crop_w/2, y_top + crop_h/2) with rotation, scale, perspective
    cx_r, cy_r = crop_w * 0.5, crop_h * 0.5
    rad = np.deg2rad(angle_deg)
    ca, sa = np.cos(rad), np.sin(rad)

    # Map p_right (centered) -> perturbed camera -> placed at (x_right + cx_r, y_top + cy_r) in src_img
    T_center = np.array([[1, 0, -cx_r], [0, 1, -cy_r], [0, 0, 1]], dtype=np.float64)
    R_scale = np.array([
        [scale * ca, -scale * sa, 0.0],
        [scale * sa,  scale * ca, 0.0],
        [persp_x,     persp_y,    1.0],
    ], dtype=np.float64)
    T_place = np.array([
        [1.0, 0.0, float(x_right) + cx_r],
        [0.0, 1.0, float(y_top) + cy_r],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # H_right_to_src maps right_base coords -> src_img coords
    H_right_to_src = T_place @ R_scale @ T_center

    # Verify all 4 corners of right_base stay strictly inside src_img so there are zero border artifacts
    corners_r = np.array([
        [0.0, 0.0, 1.0],
        [crop_w - 1.0, 0.0, 1.0],
        [crop_w - 1.0, crop_h - 1.0, 1.0],
        [0.0, crop_h - 1.0, 1.0],
    ]).T
    mapped = H_right_to_src @ corners_r
    mapped /= mapped[2:3, :]
    xs, ys = mapped[0, :], mapped[1, :]
    if xs.min() < 0 or xs.max() >= src_w or ys.min() < 0 or ys.max() >= src_h:
        raise ValueError(
            f"Right view corners out of bounds: x=[{xs.min():.1f},{xs.max():.1f}], "
            f"y=[{ys.min():.1f},{ys.max():.1f}] vs ({src_w},{src_h})"
        )

    # Inverse warp right_base from src_img using H_right_to_src (WARP_INVERSE_MAP)
    right_base = cv2.warpPerspective(
        src_img,
        H_right_to_src,
        (crop_w, crop_h),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
    )

    if brightness_gain != 1.0 or noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        rf = right_base.astype(np.float32) * brightness_gain
        if noise_sigma > 0.0:
            rf += rng.normal(0.0, noise_sigma, size=rf.shape).astype(np.float32)
        right_base = np.clip(np.round(rf), 0, 255).astype(np.uint8)

    # Ground-truth homography mapping right_base -> left_base:
    # p_left = inv(T_left) * H_right_to_src * p_right
    H_gt_base = np.linalg.inv(T_left) @ H_right_to_src
    H_gt_base /= H_gt_base[2, 2]
    return left_base, right_base, H_gt_base


def scale_homography(H_base: np.ndarray, base_w: int, base_h: int, target_w: int, target_h: int) -> np.ndarray:
    """Scale homography H_base (from base_w x base_h) to target_w x target_h."""
    sx = target_w / float(base_w)
    sy = target_h / float(base_h)
    S = np.diag([sx, sy, 1.0])
    S_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])
    H_scaled = S @ H_base @ S_inv
    H_scaled /= H_scaled[2, 2]
    return H_scaled


def center_crop_16_9(img: np.ndarray, y_offset: int = 120) -> np.ndarray:
    """Crop 1280x960 (4:3) image to 1280x720 (16:9) keeping chosen vertical offset."""
    h, w = img.shape[:2]
    target_h = int(round(w * 9.0 / 16.0))
    assert y_offset + target_h <= h
    return img[y_offset : y_offset + target_h, 0:w].copy()


def main() -> None:
    ensure_dir(PREPARED_DIR)
    ensure_dir(SYNTH_DIR)

    metadata = {"sites": {}, "synthetic": {}}

    # -------------------------------------------------------------------------
    # Standard Site 1: Outdoor (skyline & bridge walkway)
    # -------------------------------------------------------------------------
    outdoor = imread_unicode(os.path.join(DATASET_DIR, "outdoor.jpg"))
    crop_w, crop_h = 768, 432  # exact 16:9 inside 1280x960
    l1, r1, H1 = make_projective_pair_from_single(
        outdoor, y_top=290, crop_w=crop_w, crop_h=crop_h,
        x_left=40, x_right=450,  # ~46.6% overlap
        angle_deg=2.2, scale=0.96, persp_x=8e-5, persp_y=-3e-5,
        brightness_gain=0.98, noise_sigma=1.0, seed=101
    )
    save_multi_res(l1, r1, os.path.join(PREPARED_DIR, "site1_outdoor"))
    metadata["sites"]["site1_outdoor"] = {
        "type": "standard",
        "source": "outdoor.jpg",
        "H_gt_small": scale_homography(H1, crop_w, crop_h, 1280, 720).tolist(),
    }

    # -------------------------------------------------------------------------
    # Standard Site 2: Indoor (team classroom/lab)
    # -------------------------------------------------------------------------
    indoor = imread_unicode(os.path.join(DATASET_DIR, "indoor.jpg"))
    l2, r2, H2 = make_projective_pair_from_single(
        indoor, y_top=240, crop_w=crop_w, crop_h=crop_h,
        x_left=50, x_right=460,  # ~46.6% overlap
        angle_deg=-1.8, scale=0.97, persp_x=-6e-5, persp_y=4e-5,
        brightness_gain=1.01, noise_sigma=1.0, seed=102
    )
    save_multi_res(l2, r2, os.path.join(PREPARED_DIR, "site2_indoor"))
    metadata["sites"]["site2_indoor"] = {
        "type": "standard",
        "source": "indoor.jpg",
        "H_gt_small": scale_homography(H2, crop_w, crop_h, 1280, 720).tolist(),
    }

    # -------------------------------------------------------------------------
    # Standard Site 3: Building Outdoor (towers & trees)
    # -------------------------------------------------------------------------
    b_out = imread_unicode(os.path.join(DATASET_DIR, "building_outdoor.jpg"))
    l3, r3, H3 = make_projective_pair_from_single(
        b_out, y_top=220, crop_w=crop_w, crop_h=crop_h,
        x_left=40, x_right=455,  # ~46% overlap
        angle_deg=2.5, scale=0.95, persp_x=7e-5, persp_y=4e-5,
        brightness_gain=0.99, noise_sigma=1.0, seed=103
    )
    save_multi_res(l3, r3, os.path.join(PREPARED_DIR, "site3_building_outdoor"))
    metadata["sites"]["site3_building_outdoor"] = {
        "type": "standard",
        "source": "building_outdoor.jpg",
        "H_gt_small": scale_homography(H3, crop_w, crop_h, 1280, 720).tolist(),
    }

    # -------------------------------------------------------------------------
    # Challenging Site 4: Building Indoor behind glass (real dual shot!)
    #   - Window reflections (diagonal fluorescent tubes), ~1.25x scale change,
    #     repetitive skyscraper window grids, and moving street vehicles.
    # -------------------------------------------------------------------------
    b_in1 = imread_unicode(os.path.join(DATASET_DIR, "building_indoor.jpg"))
    b_in2 = imread_unicode(os.path.join(DATASET_DIR, "building_indoor_2.jpg"))
    cw4, ch4 = 864, 486  # 16:9 crop keeping overlap ~46% (strictly within 30-50%)
    l4 = b_in2[230:230 + ch4, 0:cw4]
    r4 = b_in1[230:230 + ch4, 416:416 + cw4]
    save_multi_res(l4, r4, os.path.join(PREPARED_DIR, "site4_challenging_glass"))
    metadata["sites"]["site4_challenging_glass"] = {
        "type": "challenging",
        "source": ["building_indoor_2.jpg", "building_indoor.jpg"],
        "crop_w": cw4,
        "crop_h": ch4,
        "notes": "Real glass-window pair (left=building_indoor_2[0:864,230:716], right=building_indoor[416:1280,230:716]) with ~46% overlap, fluorescent reflections, ~1.25x zoom shift, repetitive windows, and moving vehicles.",
    }

    # -------------------------------------------------------------------------
    # Dedicated Synthetic Ground-Truth Verification Pair (Section 3.5 Correctness)
    #   Stronger projective warp (4.0 deg roll, 0.92x scale, projective tilt)
    #   + Gaussian sensor noise sigma=2.0, completely independent of C++ V0.
    # -------------------------------------------------------------------------
    ls, rs, Hs = make_projective_pair_from_single(
        outdoor, y_top=260, crop_w=736, crop_h=414,
        x_left=60, x_right=440,
        angle_deg=4.0, scale=0.92, persp_x=1.2e-4, persp_y=-6e-5,
        brightness_gain=0.97, noise_sigma=2.0, seed=2026
    )
    save_multi_res(ls, rs, SYNTH_DIR)
    for res_name, (w, h) in RESOLUTIONS.items():
        H_res = scale_homography(Hs, 736, 414, w, h)
        metadata["synthetic"][res_name] = {
            "width": w,
            "height": h,
            "H_gt": H_res.tolist(),
        }

    gt_path = os.path.join(SYNTH_DIR, "ground_truth.json")
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Prepared dataset written to:", PREPARED_DIR)
    print("Synthetic verification set written to:", SYNTH_DIR)
    print("Metadata written to:", gt_path)


if __name__ == "__main__":
    main()
