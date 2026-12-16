/**
 * @file v1/internal.cuh
 * @brief V1 Basic CUDA stage entry points (Stages 1-6, global memory baseline).
 */

#ifndef STITCH_V1_INTERNAL_CUH
#define STITCH_V1_INTERNAL_CUH

#include "common.h"
#include "cuda_utils.cuh"
#include "helper/front_workspace.cuh"
#include "helper/match_common.cuh"
#include "helper/math_device.cuh"
#include "versions.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace v1 {

static constexpr int FRONT_BX = 32;
static constexpr int FRONT_BY = 4;

// Stage 1 (V1): Global-memory grayscale/downsample + separable 7-tap Gaussian pyramid
void launch_stage1_gray_or_down(helper::FrontWork& W, int level,
                                const StitchConfig& cfg, helper::PhaseEvents& ev);
void launch_stage1(helper::FrontWork& W, const StitchConfig& cfg, helper::PhaseEvents& ev);

// Stage 2 (V1): FAST-9 + Harris 5x5 + 3x3 NMS binning + 1-thread/cell Top-K + 1-thread/kp IC orientation
void launch_stage2_detect(helper::FrontWork& W, const StitchConfig& cfg,
                          int num_sms, helper::PhaseEvents& ev);
void launch_stage2_offsets(helper::FrontWork& W);
void launch_stage2_topk_orient(helper::FrontWork& W, const StitchConfig& cfg,
                               helper::PhaseEvents& ev);

// Stage 3 (V1): 1-thread/keypoint 256-bit rotated BRIEF descriptors
void launch_stage3(helper::FrontWork& W, const StitchConfig& cfg,
                   helper::PhaseEvents& ev, double ph_ms[helper::PH_COUNT]);

// Stage 4 (V1): Brute-force Hamming matching (__popc) + Lowe's ratio test (global memory)
void run_stage4_match(const DeviceFeatures& fa, const DeviceFeatures& fb,
                      const StitchConfig& cfg, std::vector<helper::GpuMatch>& out_matches,
                      StageTimings& t);

void launch_stage4_on_device(const DeviceFeatures& fa, const DeviceFeatures& fb,
                             const StitchConfig& cfg,
                             helper::GpuMatch* d_matches, int* d_match_count,
                             cudaStream_t stream,
                             std::vector<helper::GpuMatch>& out_matches,
                             double& out_kernel_ms, double& out_d2h_ms);

// Stage 5 (V1): GPU RANSAC 4-pt DLT + linear best-hypothesis scan + CPU DLT/LM refinement
bool run_stage5_ransac(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms);

// Stage 6 (V1): Canvas bounds + global-atomic gain compensation + inverse bilinear warp & feathering
void run_stage6_warp_blend(const ImageRGB& img_a, const ImageRGB& img_b,
                           bool h_ok, const StitchConfig& cfg, StitchResult& res);

}  // namespace v1

#endif  // STITCH_V1_INTERNAL_CUH
