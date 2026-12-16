/**
 * @file v1/pipeline.cu
 * @brief V1 CUDA pipeline coordinator (Stages 1-6) and version registry hooks.
 */

#include "internal.cuh"
#include "helper/pipeline_common.cuh"

void back_v1(const ImageRGB& img_a, const ImageRGB& img_b,
             const DeviceFeatures& fa, const DeviceFeatures& fb,
             const StitchConfig& cfg, StitchResult& res) {
    helper::run_back_pipeline(
        img_a, img_b, fa, fb, cfg, res,
        v1::run_stage4_match,
        v1::run_stage5_ransac,
        v1::run_stage6_warp_blend);
}

// Front-end (Stages 1-3) of this version now lives in src/vfront/front.cu (midterm V0 algorithm).
REGISTER_BACK_VERSION(1, back_v1)
REGISTER_RANSAC_VERSION(1, v1::run_stage5_ransac)
