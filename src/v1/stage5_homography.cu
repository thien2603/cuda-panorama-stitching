/**
 * @file v1/stage5_homography.cu
 * @brief V1 Stage 5 (CUDA): Parallel RANSAC 4-pt DLT evaluation (via helper/ransac_eval.cuh)
 *        paired with a straightforward single-thread linear best-hypothesis scan
 *        (replaced by a 256-thread shared-memory tree reduction in V3).
 */

#include "internal.cuh"
#include "helper/ransac_eval.cuh"

namespace v1 {
namespace {

// Straightforward single-thread linear scan in global memory (parallel reduction in V3)
__global__ void ransac_find_best_v1(
    const int* __restrict__ counts,
    const double* __restrict__ err_sums,
    const double* __restrict__ Hs,
    int iterations,
    int* __restrict__ out_best_count,
    double* __restrict__ out_best_H) {
    int best_c = -1;
    double best_e = 1e30;
    int best_i = iterations;

    for (int i = 0; i < iterations; ++i) {
        const int c = counts[i];
        const double e = err_sums[i];
        if (helper::d_better_hypothesis(c, e, i, best_c, best_e, best_i)) {
            best_c = c;
            best_e = e;
            best_i = i;
        }
    }

    *out_best_count = best_c;
    if (best_c >= 4 && best_i < iterations) {
        const size_t h_base = static_cast<size_t>(best_i) * 9u;
        for (int k = 0; k < 9; ++k) {
            out_best_H[k] = Hs[h_base + static_cast<size_t>(k)];
        }
    }
}

}  // namespace

bool run_stage5_ransac(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms) {
    return helper::run_ransac_with_temp_buffers(
        ax, ay, bx, by, iterations, reproj_thresh, seed,
        out_H, out_inliers, out_kernel_ms, out_h2d_ms, out_d2h_ms, out_cpu_refine_ms,
        [](const int* d_counts, const double* d_err_sums, const double* d_Hs,
           int iters, int* d_best_count, double* d_best_H, cudaStream_t stream) {
            ransac_find_best_v1<<<1, 1, 0, stream>>>(
                d_counts, d_err_sums, d_Hs, iters, d_best_count, d_best_H);
        });
}

}  // namespace v1
