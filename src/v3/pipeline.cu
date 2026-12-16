/**
 * @file v3/pipeline.cu
 * @brief V3 CUDA pipeline coordinator:
 *        - Stages 1-3: Reuses V2 Stage 1, Top-K/orient & Stage 3; adds V3 split FAST/Harris + warp NMS
 *        - Stage 4: Reuses V2 shared-memory tiled matching
 *        - Stage 5: V3 256-thread __shared__ parallel tree reduction RANSAC
 *        - Stage 6: Reuses V2 warp & blend
 */

#include "internal.cuh"
#include "helper/pipeline_common.cuh"

void front_v3(const ImageRGB& img, const StitchConfig& cfg,
              DeviceFeatures& out, cudaStream_t, StageTimings& t) {
    helper::run_front_pipeline(
        img, cfg, out, t, nullptr,
        v2::launch_stage1,
        v3::launch_stage2_detect,
        v2::launch_stage2_topk_orient,
        v2::launch_stage3);
}

void back_v3(const ImageRGB& img_a, const ImageRGB& img_b,
             const DeviceFeatures& fa, const DeviceFeatures& fb,
             const StitchConfig& cfg, StitchResult& res) {
    helper::run_back_pipeline(
        img_a, img_b, fa, fb, cfg, res,
        v2::run_stage4_match,
        v3::run_stage5_ransac,
        v2::run_stage6_warp_blend);
}

REGISTER_FRONT_VERSION(3, front_v3)
REGISTER_BACK_VERSION(3, back_v3)
REGISTER_RANSAC_VERSION(3, v3::run_stage5_ransac)
