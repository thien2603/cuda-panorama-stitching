/**
 * @file v2/pipeline.cu
 * @brief V2 CUDA pipeline coordinator:
 *        - Stages 1-3: __constant__ Gaussian weights, Bitonic Sort + Rank-Merge Top-K,
 *                      warp-per-keypoint IC orientation & rBRIEF (__ballot_sync)
 *        - Stage 4: Shared-memory tiled 256-bit Hamming matching
 *        - Stage 5: Reuses V1 RANSAC
 *        - Stage 6: __constant__ H_inv + __shared__ gain_comp + __ldg 32x8 warp_blend
 */

#include "internal.cuh"
#include "helper/pipeline_common.cuh"

void front_v2(const ImageRGB& img, const StitchConfig& cfg,
              DeviceFeatures& out, cudaStream_t, StageTimings& t) {
    helper::run_front_pipeline(
        img, cfg, out, t, nullptr,
        v2::launch_stage1,
        v1::launch_stage2_detect,
        v2::launch_stage2_topk_orient,
        v2::launch_stage3);
}

void back_v2(const ImageRGB& img_a, const ImageRGB& img_b,
             const DeviceFeatures& fa, const DeviceFeatures& fb,
             const StitchConfig& cfg, StitchResult& res) {
    helper::run_back_pipeline(
        img_a, img_b, fa, fb, cfg, res,
        v2::run_stage4_match,
        v1::run_stage5_ransac,
        v2::run_stage6_warp_blend);
}

REGISTER_FRONT_VERSION(2, front_v2)
REGISTER_BACK_VERSION(2, back_v2)
REGISTER_RANSAC_VERSION(2, v1::run_stage5_ransac)
