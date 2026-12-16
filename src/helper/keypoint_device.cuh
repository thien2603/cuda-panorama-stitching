/**
 * @file helper/keypoint_device.cuh
 * @brief Shared Stage 2 Keypoint Detection primitives (used by V1 and V3):
 *        - Area-proportional per-level keypoint quota allocation
 *        - Deterministic 3x3 Non-Maximum Suppression check
 *        - Exact integer-moment Intensity Centroid orientation (Rublee et al., 2011)
 */

#ifndef STITCH_HELPER_KEYPOINT_DEVICE_CUH
#define STITCH_HELPER_KEYPOINT_DEVICE_CUH

#include "common.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace helper {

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
