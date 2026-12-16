/**
 * @file v2/internal.cuh
 * @brief V2 Optimization entry points:
 *        - Stage 1: __constant__ Gaussian weights (gaussian_blur_h/v_const)
 *        - Stage 2: Bitonic Sort + 40-way Parallel Rank-Merge (512 threads/cell) + warp IC orientation
 *        - Stage 3: Warp-per-keypoint rBRIEF (__ballot_sync), keeping keypoint count on GPU
 *        - Stage 4: Shared-memory tiled 256-bit Hamming matching (128x fewer global reads of desc_b)
 *        - Stage 6: __constant__ H_inv + __shared__ block privatization + __ldg 32x8 warp_blend
 */

#ifndef STITCH_V2_INTERNAL_CUH
#define STITCH_V2_INTERNAL_CUH

#include "v1/internal.cuh"

namespace v2 {

// Stage 1 (V2): Grayscale/downsample + __constant__ 7-tap separable Gaussian blur
void launch_stage1(helper::FrontWork& W, const StitchConfig& cfg, helper::PhaseEvents& ev);

// Stage 2 (V2): On-GPU Bitonic Sort + 40-way Rank-Merge + warp-per-keypoint IC orientation
void launch_stage2_topk_orient(helper::FrontWork& W, const StitchConfig& cfg,
                               helper::PhaseEvents& ev);

// Stage 3 (V2): Warp-per-keypoint rBRIEF (__ballot_sync) without pre-stage host sync
void launch_stage3(helper::FrontWork& W, const StitchConfig& cfg,
                   helper::PhaseEvents& ev, double ph_ms[helper::PH_COUNT]);

// Stage 4 (V2): Shared-memory tiled brute-force Hamming matching (__popc) + Lowe's ratio test
void run_stage4_match(const DeviceFeatures& fa, const DeviceFeatures& fb,
                      const StitchConfig& cfg, std::vector<helper::GpuMatch>& out_matches,
                      StageTimings& t);

void launch_stage4_on_device(const DeviceFeatures& fa, const DeviceFeatures& fb,
                             const StitchConfig& cfg,
                             helper::GpuMatch* d_matches, int* d_match_count,
                             cudaStream_t stream,
                             std::vector<helper::GpuMatch>& out_matches,
                             double& out_kernel_ms, double& out_d2h_ms);

// Stage 6 (V2): __constant__ H_inv + __shared__ block-privatized gain_comp + __ldg warp_blend
void run_stage6_warp_blend(const ImageRGB& img_a, const ImageRGB& img_b,
                           bool h_ok, const StitchConfig& cfg, StitchResult& res);

void launch_stage6_on_device(const uint8_t* d_img_a, int wa, int ha,
                             const uint8_t* d_img_b, int wb, int hb,
                             const double H_inv[9], int off_x, int off_y,
                             int out_w, int out_h, bool enable_gain_comp,
                             unsigned long long* d_accum,
                             uint8_t* d_out, cudaStream_t stream,
                             double& out_kernel_ms, double& out_d2h_ms);

}  // namespace v2

#endif  // STITCH_V2_INTERNAL_CUH
