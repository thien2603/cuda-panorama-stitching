/**
 * @file v1/internal.cuh
 * @brief Internal shared structs and per-stage entry points for V1 Basic CUDA.
 *        Follows SUBMISSION_FULL.md Section 3: straightforward 1-thread-per-unit
 *        kernels using global memory only (optimizations reserved for V2..V4).
 */

#ifndef STITCH_V1_INTERNAL_CUH
#define STITCH_V1_INTERNAL_CUH

#include "common.h"
#include "cuda_utils.cuh"
#include "versions.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace v1 {

static constexpr int MAX_PYR_LEVELS = 16;

// Compact NMS candidate transferred D2H for deterministic 8x5 Top-K selection
struct GpuCandidateV1 {
    int16_t lx;
    int16_t ly;
    float score;
};

// Lightweight view of GPU pyramid smooth buffers passed by value to Stage 2 & Stage 3 kernels
struct PyramidMetaV1 {
    const uint8_t* smooth[MAX_PYR_LEVELS];
    int w[MAX_PYR_LEVELS];
    int h[MAX_PYR_LEVELS];
};

// Plain per-level GPU image pyramid (straightforward cudaMalloc / cudaFree per level)
struct PyramidGpuV1 {
    int num_levels = 0;
    int w[MAX_PYR_LEVELS] = {0};
    int h[MAX_PYR_LEVELS] = {0};
    float scale[MAX_PYR_LEVELS] = {1.0f};
    uint8_t* d_raw[MAX_PYR_LEVELS] = {nullptr};
    uint8_t* d_smooth[MAX_PYR_LEVELS] = {nullptr};

    PyramidMetaV1 make_meta() const {
        PyramidMetaV1 m;
        for (int l = 0; l < MAX_PYR_LEVELS; ++l) {
            m.smooth[l] = (l < num_levels) ? d_smooth[l] : nullptr;
            m.w[l] = (l < num_levels) ? w[l] : 0;
            m.h[l] = (l < num_levels) ? h[l] : 0;
        }
        return m;
    }

    void release() {
        for (int l = 0; l < num_levels; ++l) {
            if (d_raw[l])    { CUDA_CHECK(cudaFree(d_raw[l]));    d_raw[l] = nullptr; }
            if (d_smooth[l]) { CUDA_CHECK(cudaFree(d_smooth[l])); d_smooth[l] = nullptr; }
        }
        num_levels = 0;
    }
};

// Compact match record carrying coordinates directly from GPU DeviceFeatures
struct GpuMatchV1 {
    int idx_a;
    int idx_b;
    int dist;
    float ax;
    float ay;
    float bx;
    float by;
};

// Stage 1: Grayscale + separable 7x7 Gaussian + 6-level bilinear pyramid (global memory)
void run_stage1_preproc(const ImageRGB& img, const StitchConfig& cfg,
                        PyramidGpuV1& pyr, StageTimings& t);

// Reusable Stage 1 kernel launcher on caller-owned buffers & stream (used by V4 CachedWorkspace)
void launch_stage1_on_device(const uint8_t* d_rgb, float* d_blur_tmp,
                             const float* d_gauss_k,
                             uint8_t* const* d_raw, uint8_t* const* d_smooth,
                             const int* w, const int* h, int num_levels,
                             cudaStream_t stream, double& out_kernel_ms);

// Stage 2: FAST-9 + Harris 5x5 + 3x3 NMS compaction + 8x5 Top-K + IC orientation (global memory)
// Outputs level-local keypoint coords (d_lx, d_ly) for Stage 3 descriptor extraction.
void run_stage2_detect(const StitchConfig& cfg, const PyramidGpuV1& pyr,
                       DeviceFeatures& out, float*& d_lx, float*& d_ly,
                       StageTimings& t);

// Reusable verbatim-OpenCV FAST-9 + Harris 5x5 launcher (shared by V1..V4)
void launch_fast9_harris_v1(const uint8_t* d_raw, float* d_score_map,
                            int w, int h, int border, int fast_thresh,
                            float harris_k, cudaStream_t stream);

// Stage 3: 256-bit rotated BRIEF descriptors directly into GPU DeviceFeatures (global memory)
void run_stage3_describe(const PyramidGpuV1& pyr, const float* d_lx, const float* d_ly,
                         DeviceFeatures& out, StageTimings& t);

// Reusable Stage 3 launcher on caller-owned d_pattern & stream (used by V4 CachedWorkspace)
void launch_stage3_on_device(const PyramidMetaV1& meta, const float* d_lx, const float* d_ly,
                             const int8_t* d_pattern, DeviceFeatures& out,
                             cudaStream_t stream, double& out_kernel_ms);

// Stage 4: Brute-force Hamming matching (__popc) + Lowe's ratio test (global memory)
void run_stage4_match(const DeviceFeatures& fa, const DeviceFeatures& fb,
                      const StitchConfig& cfg, std::vector<GpuMatchV1>& out_matches,
                      StageTimings& t);

// Reusable Stage 4 launcher on caller-owned GPU buffers (used by V4 CachedWorkspace)
void launch_stage4_on_device(const DeviceFeatures& fa, const DeviceFeatures& fb,
                             const StitchConfig& cfg,
                             GpuMatchV1* d_matches, int* d_match_count,
                             cudaStream_t stream,
                             std::vector<GpuMatchV1>& out_matches,
                             double& out_kernel_ms, double& out_d2h_ms);

// Stage 5: GPU RANSAC 4-pt DLT + linear best-hypothesis scan + shared CPU DLT/LM refinement
bool run_stage5_ransac(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms);

// Stage 6: Canvas bounds + GPU global-atomic gain compensation + inverse bilinear warp & feathering
void run_stage6_warp_blend(const ImageRGB& img_a, const ImageRGB& img_b,
                           bool h_ok, const StitchConfig& cfg, StitchResult& res);

}  // namespace v1

#endif  // STITCH_V1_INTERNAL_CUH
