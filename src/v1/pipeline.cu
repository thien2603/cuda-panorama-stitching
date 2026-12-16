/**
 * @file v1/pipeline.cu
 * @brief V1 CUDA pipeline coordinator (Stages 1-6) and version registry hooks.
 */

#include "internal.cuh"
#include "helper/pipeline_common.cuh"

void front_v1(const ImageRGB& img, const StitchConfig& cfg,
              DeviceFeatures& out, cudaStream_t /*s*/, StageTimings& t) {
    helper::run_front_pipeline(
        img, cfg, out, t,
        v1::run_stage1_preproc,
        v1::run_stage2_detect,
        v1::run_stage3_describe);
}

void back_v1(const ImageRGB& img_a, const ImageRGB& img_b,
             const DeviceFeatures& fa, const DeviceFeatures& fb,
             const StitchConfig& cfg, StitchResult& res) {
    helper::run_back_pipeline(
        img_a, img_b, fa, fb, cfg, res,
        v1::run_stage4_match,
        v1::run_stage5_ransac,
        v1::run_stage6_warp_blend);
}

REGISTER_FRONT_VERSION(1, front_v1)
REGISTER_BACK_VERSION(1, back_v1)
REGISTER_RANSAC_VERSION(1, v1::run_stage5_ransac)
