/**
 * @file v2/internal.cuh
 * @brief V2 Memory-Hierarchy Optimization entry points (Stages 4 & 6 only; reuses V1 S1-S3, S5).
 *        - Stage 4: Shared-memory tiled 256-bit Hamming matching (128x fewer global reads of desc_b) [R14, R15]
 *        - Stage 6: __constant__ H_inv + __shared__ block privatization in gain_comp [R19]
 *                   + read-only texture/L1 cache (__ldg) & 32x8 coalesced warp_blend [R14, R15]
 */

#ifndef STITCH_V2_INTERNAL_CUH
#define STITCH_V2_INTERNAL_CUH

#include "v1/internal.cuh"

namespace v2 {

// Stage 4 (V2): Shared-memory tiled brute-force Hamming matching (__popc) + Lowe's ratio test
void run_stage4_match(const DeviceFeatures& fa, const DeviceFeatures& fb,
                      const StitchConfig& cfg, std::vector<v1::GpuMatchV1>& out_matches,
                      StageTimings& t);

// Reusable Stage 4 launcher on caller-owned GPU buffers & stream (used by V4 CachedWorkspace)
void launch_stage4_on_device(const DeviceFeatures& fa, const DeviceFeatures& fb,
                             const StitchConfig& cfg,
                             v1::GpuMatchV1* d_matches, int* d_match_count,
                             cudaStream_t stream,
                             std::vector<v1::GpuMatchV1>& out_matches,
                             double& out_kernel_ms, double& out_d2h_ms);

// Stage 6 (V2): __constant__ H_inv + __shared__ block-privatized gain_comp + __ldg warp_blend
void run_stage6_warp_blend(const ImageRGB& img_a, const ImageRGB& img_b,
                           bool h_ok, const StitchConfig& cfg, StitchResult& res);

// Exposed Stage 6 launcher on resident GPU buffers (reused by V4 to avoid redundant H2D & cudaMalloc)
void launch_stage6_on_device(const uint8_t* d_img_a, int wa, int ha,
                             const uint8_t* d_img_b, int wb, int hb,
                             const double H_inv[9], int off_x, int off_y,
                             int out_w, int out_h, bool enable_gain_comp,
                             unsigned long long* d_accum,
                             uint8_t* d_out, cudaStream_t stream,
                             double& out_kernel_ms, double& out_d2h_ms);

}  // namespace v2

#endif  // STITCH_V2_INTERNAL_CUH
