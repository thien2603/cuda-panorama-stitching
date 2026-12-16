/**
 * @file helper/warp_blend.cuh
 * @brief Shared Stage 6 Warping & Blending helpers (used by V1, V2, and V4):
 *        - Panorama bounding-box validation and inverse homography computation
 *        - Overlap RGB gain ratio calculation (clamped to [0.80, 1.25])
 *        - Analytic distance-to-border feathering weight on device
 */

#ifndef STITCH_HELPER_WARP_BLEND_CUH
#define STITCH_HELPER_WARP_BLEND_CUH

#include "common.h"
#include "helper/math_device.cuh"
#include "versions.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace helper {

struct CanvasBounds {
    int off_x = 0;
    int off_y = 0;
    int out_w = 0;
    int out_h = 0;
};

// Validate homography, compute H_inv, and project Image B corners to get output canvas bounds
inline bool compute_panorama_canvas(const ImageRGB& img_a, const ImageRGB& img_b,
                                    bool h_ok, const StitchResult& res,
                                    double H_inv[9], CanvasBounds& out_bounds) {
    out_bounds = CanvasBounds{};
    if (!h_ok || res.inliers < 6 || !invert_3x3(res.H, H_inv)) {
        return false;
    }

    const double corners_b[4][2] = {
        {0.0, 0.0},
        {static_cast<double>(img_b.width - 1), 0.0},
        {static_cast<double>(img_b.width - 1), static_cast<double>(img_b.height - 1)},
        {0.0, static_cast<double>(img_b.height - 1)},
    };
    double min_x = 0.0, min_y = 0.0;
    double max_x = static_cast<double>(img_a.width - 1);
    double max_y = static_cast<double>(img_a.height - 1);

    for (int i = 0; i < 4; ++i) {
        double px, py, pw;
        project_point(res.H, corners_b[i][0], corners_b[i][1], px, py, pw);
        if (pw <= 0.05) return false;
        min_x = std::min(min_x, px);
        min_y = std::min(min_y, py);
        max_x = std::max(max_x, px);
        max_y = std::max(max_y, py);
    }

    const int off_x = static_cast<int>(std::floor(min_x));
    const int off_y = static_cast<int>(std::floor(min_y));
    const int out_w = static_cast<int>(std::ceil(max_x)) - off_x + 1;
    const int out_h = static_cast<int>(std::ceil(max_y)) - off_y + 1;
    const int max_allowed_w = 3 * (img_a.width + img_b.width);
    const int max_allowed_h = 3 * std::max(img_a.height, img_b.height);
    if (out_w <= 0 || out_h <= 0 || out_w > max_allowed_w || out_h > max_allowed_h) {
        return false;
    }

    out_bounds = {off_x, off_y, out_w, out_h};
    return true;
}

// Populate fallback StitchResult when homography or canvas bounds are invalid
inline void fail_stage6_canvas(const ImageRGB& img_a, bool h_ok, StitchResult& res) {
    res.panorama = img_a;
    res.success = false;
    res.message = h_ok ? "Degenerate homography or canvas out of bounds"
                       : "Insufficient inliers for homography";
    res.timings.stage6_warp_blend_ms = 0.0;
}

// Compute per-channel RGB gain ratios from accumulated overlap sums (clamped to [0.80, 1.25])
inline void compute_rgb_gains(const unsigned long long h_accum[7], float gain[3]) {
    gain[0] = gain[1] = gain[2] = 1.0f;
    if (h_accum[6] < 100ull) return;
    for (int c = 0; c < 3; ++c) {
        if (h_accum[3 + c] > 0ull) {
            const float r = static_cast<float>(static_cast<double>(h_accum[c]) /
                                               static_cast<double>(h_accum[3 + c]));
            gain[c] = clamp_f(r, 0.80f, 1.25f);
        }
    }
}

// Analytic distance-to-border linear feathering weight in [1e-4, 1.0]
__device__ __forceinline__ float edge_feather_weight(float x, float y, int w, int h) {
    const float wx = fminf(x + 1.0f, static_cast<float>(w) - x) / (0.5f * static_cast<float>(w));
    const float wy = fminf(y + 1.0f, static_cast<float>(h) - y) / (0.5f * static_cast<float>(h));
    return clamp_f(fminf(wx, wy), 1e-4f, 1.0f);
}

}  // namespace helper

#endif  // STITCH_HELPER_WARP_BLEND_CUH
