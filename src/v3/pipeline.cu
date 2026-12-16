/**
 * @file v3/pipeline.cu
 * @brief V3 CUDA pipeline coordinator: builds cumulatively on V2 by adding algorithmic
 *        parallelism in Stage 2 (100% GPU Bitonic Sort + Parallel Rank-Merge Top-K)
 *        and Stage 5 (256-thread __shared__ parallel tree reduction).
 */

#include "internal.cuh"
#include "helper/pipeline_common.cuh"

void front_v3(const ImageRGB& img, const StitchConfig& cfg,
              DeviceFeatures& out, cudaStream_t /*s*/, StageTimings& t) {
    helper::run_front_pipeline(
        img, cfg, out, t,
        v1::run_stage1_preproc,
        v3::run_stage2_detect,      // V3 optimized Stage 2
        v1::run_stage3_describe);
}

void back_v3(const ImageRGB& img_a, const ImageRGB& img_b,
             const DeviceFeatures& fa, const DeviceFeatures& fb,
             const StitchConfig& cfg, StitchResult& res) {
    helper::run_back_pipeline(
        img_a, img_b, fa, fb, cfg, res,
        v2::run_stage4_match,       // Keep V2 Stage 4
        v3::run_stage5_ransac,      // V3 optimized Stage 5
        v2::run_stage6_warp_blend); // Keep V2 Stage 6
}

REGISTER_FRONT_VERSION(3, front_v3)
REGISTER_BACK_VERSION(3, back_v3)
REGISTER_RANSAC_VERSION(3, v3::run_stage5_ransac)
