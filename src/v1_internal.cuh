/**
 * @file v1_internal.cuh
 * @brief Internal shared structs and per-stage entry points for V1 CUDA modules.
 */

#ifndef STITCH_V1_INTERNAL_CUH
#define STITCH_V1_INTERNAL_CUH

#include "common.h"
#include "cuda_utils.cuh"
#include "versions.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace v1 {

static constexpr int MAX_PYR_LEVELS = 16;

// Compact 8-byte NMS candidate transferred D2H for deterministic 8x5 Top-K selection [R14]
struct GpuCandidateV1 {
    int16_t lx;
    int16_t ly;
    float score;
};

// Pass-by-value pyramid pointers so Stage 2 orientation & Stage 3 rBRIEF launch
// a single balanced 1D grid across all keypoints from all levels [R14]
struct PyramidMetaV1 {
    const uint8_t* smooth[MAX_PYR_LEVELS];
    int w[MAX_PYR_LEVELS];
    int h[MAX_PYR_LEVELS];
};

// Single 256-byte-aligned contiguous device slab shared across Stages 1-3 [R14]
struct FrontSlabV1 {
    int num_levels = 0;
    int max_cands = 0;
    size_t max_kps = 0;
    int pyr_w[MAX_PYR_LEVELS] = {0};
    int pyr_h[MAX_PYR_LEVELS] = {0};
    float pyr_scale[MAX_PYR_LEVELS] = {1.0f};

    uint8_t* d_slab = nullptr;
    uint8_t* d_rgb = nullptr;
    float* d_blur_tmp = nullptr;   // aliases d_score_map (non-overlapping lifetimes)
    float* d_score_map = nullptr;
    float* d_gauss_k = nullptr;
    int8_t* d_pattern = nullptr;
    GpuCandidateV1* d_cands = nullptr;
    int* d_cand_count = nullptr;
    float* d_lx = nullptr;
    float* d_ly = nullptr;
    uint8_t* d_raw[MAX_PYR_LEVELS] = {nullptr};
    uint8_t* d_smooth[MAX_PYR_LEVELS] = {nullptr};

    PyramidMetaV1 make_meta() const {
        PyramidMetaV1 m;
        for (int l = 0; l < MAX_PYR_LEVELS; ++l) {
            m.smooth[l] = (l < num_levels) ? d_smooth[l] : nullptr;
            m.w[l] = (l < num_levels) ? pyr_w[l] : 0;
            m.h[l] = (l < num_levels) ? pyr_h[l] : 0;
        }
        return m;
    }

    void release() {
        if (d_slab) {
            CUDA_CHECK(cudaFree(d_slab));
            d_slab = nullptr;
        }
    }
};

// Compact POD match struct carrying coordinates directly from GPU DeviceFeatures
struct GpuMatchV1 {
    int idx_a;
    int idx_b;
    int dist;
    float ax;
    float ay;
    float bx;
    float by;
};

// Stage 1: Allocate single slab, upload image/weights/pattern, build 6-level pyramid
void run_stage1_preproc(const ImageRGB& img, const StitchConfig& cfg,
                        FrontSlabV1& slab, cudaStream_t s, StageTimings& t);

// Stage 2: FAST-9 (verbatim OpenCV CUDA) + Harris 5x5 + 3x3 NMS + 8x5 Top-K + IC angle
void run_stage2_detect(const StitchConfig& cfg, const FrontSlabV1& slab,
                       DeviceFeatures& out, cudaStream_t s, StageTimings& t);

// Stage 3: 256-bit rotated BRIEF descriptors directly into GPU DeviceFeatures
void run_stage3_describe(const FrontSlabV1& slab, DeviceFeatures& out,
                         cudaStream_t s, StageTimings& t);

// Stage 4: Brute-force __popc Hamming matching + Lowe's ratio test
void run_stage4_match(const DeviceFeatures& fa, const DeviceFeatures& fb,
                      const StitchConfig& cfg, std::vector<GpuMatchV1>& out_matches,
                      StageTimings& t);

// Stage 5: GPU RANSAC + reduction + shared CPU all-inlier DLT/LM refinement
bool run_stage5_ransac(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms);

// Stage 6: Canvas bounds + GPU gain compensation + inverse bilinear warp & feathering
void run_stage6_warp_blend(const ImageRGB& img_a, const ImageRGB& img_b,
                           bool h_ok, const StitchConfig& cfg, StitchResult& res);

}  // namespace v1

#endif  // STITCH_V1_INTERNAL_CUH
