/**
 * @file helper/pyramid.cuh
 * @brief Shared GPU image pyramid metadata/containers, scale-pyramid geometry
 *        computation, and DeviceFeatures GPU allocation helpers (Stages 1-3).
 */

#ifndef STITCH_HELPER_PYRAMID_CUH
#define STITCH_HELPER_PYRAMID_CUH

#include "common.h"
#include "cuda_utils.cuh"
#include "versions.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace helper {

static constexpr int MAX_PYR_LEVELS = 16;

// Lightweight view of GPU smoothed pyramid buffers passed by value to kernels
struct PyramidMeta {
    const uint8_t* smooth[MAX_PYR_LEVELS];
    int w[MAX_PYR_LEVELS];
    int h[MAX_PYR_LEVELS];
};

// Build PyramidMeta from an array of device smooth buffer pointers and dimensions
inline PyramidMeta make_pyramid_meta(uint8_t* const* d_smooth,
                                     const int* w, const int* h,
                                     int num_levels) {
    PyramidMeta m;
    for (int l = 0; l < MAX_PYR_LEVELS; ++l) {
        m.smooth[l] = (l < num_levels) ? d_smooth[l] : nullptr;
        m.w[l] = (l < num_levels) ? w[l] : 0;
        m.h[l] = (l < num_levels) ? h[l] : 0;
    }
    return m;
}

// Compute pyramid level dimensions, scales, and optional flat pixel offsets.
// Returns total pixels summed across all pyramid levels.
inline size_t compute_pyramid_geometry(int base_w, int base_h,
                                       const StitchConfig& cfg,
                                       int& out_levels,
                                       int w[MAX_PYR_LEVELS],
                                       int h[MAX_PYR_LEVELS],
                                       float scale[MAX_PYR_LEVELS],
                                       size_t* out_offsets = nullptr) {
    const int L = std::min(std::max(1, cfg.num_levels), MAX_PYR_LEVELS);
    out_levels = L;
    w[0] = base_w;
    h[0] = base_h;
    scale[0] = 1.0f;
    if (out_offsets) out_offsets[0] = 0u;

    size_t total_pixels = static_cast<size_t>(w[0]) * static_cast<size_t>(h[0]);
    double inv_scale = 1.0;
    for (int l = 1; l < L; ++l) {
        inv_scale /= static_cast<double>(cfg.scale_factor);
        w[l] = std::max(64, static_cast<int>(std::round(base_w * inv_scale)));
        h[l] = std::max(48, static_cast<int>(std::round(base_h * inv_scale)));
        scale[l] = static_cast<float>(base_w) / static_cast<float>(w[l]);
        if (out_offsets) out_offsets[l] = total_pixels;
        total_pixels += static_cast<size_t>(w[l]) * static_cast<size_t>(h[l]);
    }
    return total_pixels;
}

// Plain per-level GPU image pyramid (used by V1-V3; V4 packs into flat cached buffers)
struct PyramidGpu {
    int num_levels = 0;
    int w[MAX_PYR_LEVELS] = {0};
    int h[MAX_PYR_LEVELS] = {0};
    float scale[MAX_PYR_LEVELS] = {1.0f};
    uint8_t* d_raw[MAX_PYR_LEVELS] = {nullptr};
    uint8_t* d_smooth[MAX_PYR_LEVELS] = {nullptr};

    PyramidMeta make_meta() const {
        return make_pyramid_meta(d_smooth, w, h, num_levels);
    }

    void release() {
        for (int l = 0; l < num_levels; ++l) {
            if (d_raw[l])    { CUDA_CHECK(cudaFree(d_raw[l]));    d_raw[l] = nullptr; }
            if (d_smooth[l]) { CUDA_CHECK(cudaFree(d_smooth[l])); d_smooth[l] = nullptr; }
        }
        num_levels = 0;
    }
};

// Allocate the 6 SoA device arrays inside DeviceFeatures for up to cap_kps keypoints
inline void alloc_device_features(DeviceFeatures& out, size_t cap_kps) {
    CUDA_CHECK(cudaMalloc(&out.x,     cap_kps * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.y,     cap_kps * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.score, cap_kps * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.angle, cap_kps * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.level, cap_kps * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&out.desc,  cap_kps * 8u * sizeof(uint32_t)));
}

}  // namespace helper

#endif  // STITCH_HELPER_PYRAMID_CUH
