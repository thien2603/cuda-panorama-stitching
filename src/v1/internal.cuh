/**
 * @file v1/internal.cuh
 * @brief Internal structs and per-stage entry points for V1 Basic CUDA
 *        (1-thread-per-unit kernels using global memory only; optimizations in V2-V4).
 */

#ifndef STITCH_V1_INTERNAL_CUH
#define STITCH_V1_INTERNAL_CUH

#include "common.h"
#include "cuda_utils.cuh"
#include "helper/match_common.cuh"
#include "helper/math_device.cuh"
#include "helper/pyramid.cuh"
#include "versions.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace v1 {

// Compact NMS candidate transferred D2H for deterministic 8x5 Top-K selection in V1
struct GpuCandidateV1 {
    int16_t lx;
    int16_t ly;
    float score;
};

// Stage 1: Grayscale + separable 7x7 Gaussian + configurable bilinear pyramid (global memory)
void run_stage1_preproc(const ImageRGB& img, const StitchConfig& cfg,
                        helper::PyramidGpu& pyr, StageTimings& t);

// Reusable Stage 1 kernel launcher on caller-owned buffers & stream (used by V1 & V4)
void launch_stage1_on_device(const uint8_t* d_rgb, float* d_blur_tmp,
                             const float* d_gauss_k,
                             uint8_t* const* d_raw, uint8_t* const* d_smooth,
                             const int* w, const int* h, int num_levels,
                             cudaStream_t stream, double& out_kernel_ms);

// Stage 2: FAST-9 gate + Harris 5x5 + 3x3 NMS compaction + 8x5 Top-K + IC orientation (global memory)
void run_stage2_detect(const StitchConfig& cfg, const helper::PyramidGpu& pyr,
                       DeviceFeatures& out, float*& d_lx, float*& d_ly,
                       StageTimings& t);

// Reusable FAST-9 gate + 5x5 Harris corner response launcher (shared by V1-V4)
void launch_harris_response_v1(const uint8_t* d_raw, float* d_score_map,
                               int w, int h, int border,
                               int fast_threshold, float harris_k, cudaStream_t stream);

// Stage 3: 256-bit rotated BRIEF descriptors directly into GPU DeviceFeatures (global memory)
void run_stage3_describe(const helper::PyramidGpu& pyr, const float* d_lx, const float* d_ly,
                         DeviceFeatures& out, StageTimings& t);

// Reusable Stage 3 launcher on caller-owned d_pattern & stream (used by V1 & V4)
void launch_stage3_on_device(const helper::PyramidMeta& meta, const float* d_lx, const float* d_ly,
                             const int8_t* d_pattern, DeviceFeatures& out,
                             cudaStream_t stream, double& out_kernel_ms);

// Stage 4: Brute-force Hamming matching (__popc) + Lowe's ratio test (global memory)
void run_stage4_match(const DeviceFeatures& fa, const DeviceFeatures& fb,
                      const StitchConfig& cfg, std::vector<helper::GpuMatch>& out_matches,
                      StageTimings& t);

// Reusable Stage 4 launcher on caller-owned GPU buffers
void launch_stage4_on_device(const DeviceFeatures& fa, const DeviceFeatures& fb,
                             const StitchConfig& cfg,
                             helper::GpuMatch* d_matches, int* d_match_count,
                             cudaStream_t stream,
                             std::vector<helper::GpuMatch>& out_matches,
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
