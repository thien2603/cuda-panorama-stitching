/**
 * @file v3/pipeline.cu
 * @brief V3 CUDA pipeline coordinator: builds cumulatively on V2 by adding algorithmic
 *        parallelism in Stage 2 (100% GPU Bitonic Sort + Parallel Rank-Merge Top-K)
 *        and Stage 5 (256-thread __shared__ parallel tree reduction).
 */

#include "internal.cuh"
#include "helper/pipeline_common.cuh"

void back_v3(const ImageRGB& img_a, const ImageRGB& img_b,
             const DeviceFeatures& fa, const DeviceFeatures& fb,
             const StitchConfig& cfg, StitchResult& res) {
    helper::run_back_pipeline(
        img_a, img_b, fa, fb, cfg, res,
        v2::run_stage4_match,       // Keep V2 Stage 4
        v3::run_stage5_ransac,      // V3 optimized Stage 5
        v2::run_stage6_warp_blend); // Keep V2 Stage 6
}

// Front-end (Stages 1-3) of this version now lives in src/vfront/front.cu (midterm V0 algorithm).
REGISTER_BACK_VERSION(3, back_v3)
REGISTER_RANSAC_VERSION(3, v3::run_stage5_ransac)
