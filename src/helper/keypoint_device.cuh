/**
 * @file helper/keypoint_device.cuh
 * @brief Shared Stage 2 Keypoint Detection primitives (used across V1-V4):
 *        - 8x5 grid metadata (LevelSpec) & level quota / cell-capacity allocation
 *        - Bit-exact IEEE-754 5x5 Harris corner response (no FMA contraction)
 *        - Deterministic 3x3 Non-Maximum Suppression check
 *        - Exact integer-moment Intensity Centroid orientation (Rublee et al., 2011)
 */

#ifndef STITCH_HELPER_KEYPOINT_DEVICE_CUH
#define STITCH_HELPER_KEYPOINT_DEVICE_CUH

#include "common.h"
#include "helper/math_device.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace helper {

static constexpr int GRID_X = 8;
static constexpr int GRID_Y = 5;
static constexpr int NUM_CELLS = GRID_X * GRID_Y;

// Metadata per pyramid level for GPU-side 8x5 cell bucketing & Top-K selection
struct LevelSpec {
    int w;
    int h;
    int quota;
    int key_offset;
    int cell_cap;
    float scale;
    const uint8_t* raw;
    const uint8_t* smooth;
};

// Distribute max_keypoints across pyramid levels proportionally to level area
inline void compute_level_quotas(const int* w, const int* h, int num_levels,
                                 int max_keypoints, std::vector<int>& out_quotas) {
    out_quotas.assign(static_cast<size_t>(num_levels), 0);
    if (num_levels <= 0) return;

    double total_area = 0.0;
    for (int l = 0; l < num_levels; ++l) {
        total_area += static_cast<double>(w[l]) * h[l];
    }

    int assigned = 0;
    for (int l = 0; l < num_levels; ++l) {
        const double frac = (static_cast<double>(w[l]) * h[l]) / total_area;
        out_quotas[l] = std::max(10, static_cast<int>(std::round(max_keypoints * frac)));
        assigned += out_quotas[l];
    }
    out_quotas[0] += (max_keypoints - assigned);
}

// Compute per-level 8x5 cell capacity and total 64-bit key slots
inline void build_level_specs(const int* w, const int* h, const float* scale,
                              uint8_t* const* d_raw, uint8_t* const* d_smooth,
                              int num_levels, const StitchConfig& cfg,
                              std::vector<LevelSpec>& out_specs,
                              size_t& out_total_key_slots) {
    out_specs.resize(static_cast<size_t>(num_levels));
    std::vector<int> quotas;
    compute_level_quotas(w, h, num_levels, cfg.max_keypoints, quotas);

    size_t key_off = 0;
    for (int l = 0; l < num_levels; ++l) {
        LevelSpec& sp = out_specs[l];
        sp.w = w[l];
        sp.h = h[l];
        sp.scale = scale[l];
        sp.raw = d_raw[l];
        sp.smooth = d_smooth[l];
        sp.quota = quotas[l];

        // 3x3 NMS keeps at most 1 survivor per 2x2 block inside each 8x5 cell
        const int max_per_cell = div_up(w[l], 16) * div_up(h[l], 10);
        sp.cell_cap = std::max(64, next_pow2(max_per_cell));
        sp.key_offset = static_cast<int>(key_off);
        key_off += static_cast<size_t>(NUM_CELLS) * static_cast<size_t>(sp.cell_cap);
    }
    out_total_key_slots = key_off;
}

// 5x5 Harris corner score using explicit IEEE-754 non-fused ops (matches V0 bit-for-bit)
__device__ __forceinline__ float harris_score_5x5_dev(
    const uint8_t* __restrict__ img, int w, int x, int y, float harris_k) {
    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        const uint8_t* r_prev = img + (y + dy - 1) * w;
        const uint8_t* r_curr = img + (y + dy) * w;
        const uint8_t* r_next = img + (y + dy + 1) * w;
        for (int dx = -2; dx <= 2; ++dx) {
            const int xx = x + dx;
            const float ix = __fmul_rn(0.5f, __fsub_rn(static_cast<float>(r_curr[xx + 1]),
                                                       static_cast<float>(r_curr[xx - 1])));
            const float iy = __fmul_rn(0.5f, __fsub_rn(static_cast<float>(r_next[xx]),
                                                       static_cast<float>(r_prev[xx])));
            sxx = __fadd_rn(sxx, __fmul_rn(ix, ix));
            syy = __fadd_rn(syy, __fmul_rn(iy, iy));
            sxy = __fadd_rn(sxy, __fmul_rn(ix, iy));
        }
    }
    const float det = __fsub_rn(__fmul_rn(sxx, syy), __fmul_rn(sxy, sxy));
    const float tr = __fadd_rn(sxx, syy);
    return __fsub_rn(det, __fmul_rn(__fmul_rn(harris_k, tr), tr));
}

// Deterministic 3x3 NMS check (strict '>' for upper-left neighbors, '>=' for lower-right)
__device__ __forceinline__ bool is_nms3x3_max(
    const float* __restrict__ score_map, int w, int x, int y, float& out_score) {
    const float* rm = score_map + (y - 1) * w;
    const float* r0 = score_map + y * w;
    const float* rp = score_map + (y + 1) * w;

    const float s = r0[x];
    out_score = s;
    if (s <= 0.0f) return false;

    return (s > rm[x - 1] && s > rm[x] && s > rm[x + 1] &&
            s > r0[x - 1] && s >= r0[x + 1] &&
            s >= rp[x - 1] && s >= rp[x] && s >= rp[x + 1]);
}

// Exact integer Intensity Centroid orientation over circular r = ORB_PATCH_RADIUS patch
__device__ __forceinline__ float compute_ic_angle(
    const uint8_t* __restrict__ smooth, int w, int cx, int cy) {
    const int r2 = ORB_PATCH_RADIUS * ORB_PATCH_RADIUS;
    int m10 = 0;
    int m01 = 0;
    for (int dy = -ORB_PATCH_RADIUS; dy <= ORB_PATCH_RADIUS; ++dy) {
        const uint8_t* row = smooth + (cy + dy) * w;
        const int max_dx = static_cast<int>(sqrtf(static_cast<float>(r2 - dy * dy)));
        for (int dx = -max_dx; dx <= max_dx; ++dx) {
            const int val = static_cast<int>(row[cx + dx]);
            m10 += dx * val;
            m01 += dy * val;
        }
    }
    return static_cast<float>(atan2(static_cast<double>(m01), static_cast<double>(m10)));
}

}  // namespace helper

#endif  // STITCH_HELPER_KEYPOINT_DEVICE_CUH
