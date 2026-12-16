/**
 * @file v2/pipeline.cu
 * @brief V2 CUDA pipeline coordinator: builds on V1 by optimizing memory hierarchy
 *        in Stage 4 (shared-memory tiled 256-bit Hamming matching) and Stage 6
 *        (__constant__ H_inv, __shared__ block-privatized gain_comp, __ldg warp_blend).
 *        Reuses V1 Stages 1-3 and Stage 5 directly.
 */

#include "internal.cuh"
#include "helper/pipeline_common.cuh"

void front_v2(const ImageRGB& img, const StitchConfig& cfg,
              DeviceFeatures& out, cudaStream_t /*s*/, StageTimings& t) {
    helper::run_front_pipeline(
        img, cfg, out, t,
        v1::run_stage1_preproc,
        v1::run_stage2_detect,
        v1::run_stage3_describe);
}

void back_v2(const ImageRGB& img_a, const ImageRGB& img_b,
             const DeviceFeatures& fa, const DeviceFeatures& fb,
             const StitchConfig& cfg, StitchResult& res) {
    helper::run_back_pipeline(
        img_a, img_b, fa, fb, cfg, res,
        v2::run_stage4_match,       // V2 optimized Stage 4
        v1::run_stage5_ransac,
        v2::run_stage6_warp_blend); // V2 optimized Stage 6
}

REGISTER_FRONT_VERSION(2, front_v2)
REGISTER_BACK_VERSION(2, back_v2)
REGISTER_RANSAC_VERSION(2, v1::run_stage5_ransac)
