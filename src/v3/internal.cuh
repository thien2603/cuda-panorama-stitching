/**
 * @file v3/internal.cuh
 * @brief V3 Divergence Reduction & Algorithmic Parallelism:
 *        - Stage 2: Split FAST-9 compaction (__ballot_sync) + dense Harris + warp-aggregated NMS (__match_any_sync)
 *        - Stage 5: Parallel 256-thread __shared__ tree reduction replacing V1 serial <<<1,1>>> scan
 *        - Reuses V2 Stages 1, 2 (Top-K/orient), 3, 4, and 6.
 */

#ifndef STITCH_V3_INTERNAL_CUH
#define STITCH_V3_INTERNAL_CUH

#include "v2/internal.cuh"

namespace v3 {

// Stage 2 (V3): Split FAST-9 compaction + dense Harris + warp-aggregated NMS binning
void launch_stage2_harris_and_nms(helper::FrontWork& W, int level, const StitchConfig& cfg,
                                  int num_sms, helper::PhaseEvents& ev);
void launch_stage2_detect(helper::FrontWork& W, const StitchConfig& cfg,
                          int num_sms, helper::PhaseEvents& ev);

// Stage 5 (V3): Parallel RANSAC 4-pt DLT + __shared__ tree reduction + CPU DLT/LM refinement
bool run_stage5_ransac(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms);

bool run_stage5_ransac_with_buffers(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    float* d_ax, float* d_ay, float* d_bx, float* d_by,
    int* d_samples, int* d_counts, double* d_err_sums, double* d_Hs,
    int* d_best_count, double* d_best_H, cudaStream_t stream,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms);

}  // namespace v3

#endif  // STITCH_V3_INTERNAL_CUH
