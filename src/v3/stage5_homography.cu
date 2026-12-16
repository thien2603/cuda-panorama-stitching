/**
 * @file v3/stage5_homography.cu
 * @brief V3 Stage 5 (Algorithmic Parallelism — Parallel Tree Reduction):
 *        Reuses shared 4-pt DLT evaluation from helper/ransac_eval.cuh and replaces V1's
 *        single-thread serial scan `ransac_find_best_v1<<<1,1>>>` with a 256-thread
 *        shared-memory tree reduction `ransac_reduce_best_v3<<<1,256>>>` preserving exact
 *        tie-breaking (higher count -> lower error -> lower iter index).
 */

#include "internal.cuh"
#include "helper/ransac_eval.cuh"

namespace v3 {
namespace {

// Parallel shared-memory tree reduction (256 threads, O(log2 256) = 8 steps)
__global__ void ransac_reduce_best_v3(
    const int* __restrict__ counts,
    const double* __restrict__ err_sums,
    const double* __restrict__ Hs,
    int iterations,
    int* __restrict__ out_best_count,
    double* __restrict__ out_best_H) {
    __shared__ int s_cnt[256];
    __shared__ double s_err[256];
    __shared__ int s_idx[256];

    const int tid = threadIdx.x;
    int best_c = -1;
    double best_e = 1e30;
    int best_i = iterations;

    for (int i = tid; i < iterations; i += blockDim.x) {
        const int c = counts[i];
        const double e = err_sums[i];
        if (helper::d_better_hypothesis(c, e, i, best_c, best_e, best_i)) {
            best_c = c;
            best_e = e;
            best_i = i;
        }
    }

    s_cnt[tid] = best_c;
    s_err[tid] = best_e;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const int c2 = s_cnt[tid + stride];
            const double e2 = s_err[tid + stride];
            const int i2 = s_idx[tid + stride];
            if (helper::d_better_hypothesis(c2, e2, i2, s_cnt[tid], s_err[tid], s_idx[tid])) {
                s_cnt[tid] = c2;
                s_err[tid] = e2;
                s_idx[tid] = i2;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        *out_best_count = s_cnt[0];
        if (s_cnt[0] >= 4 && s_idx[0] < iterations) {
            const size_t h_base = static_cast<size_t>(s_idx[0]) * 9u;
            for (int k = 0; k < 9; ++k) {
                out_best_H[k] = Hs[h_base + static_cast<size_t>(k)];
            }
        }
    }
}

void launch_reduce_best_v3(
    const int* d_counts, const double* d_err_sums, const double* d_Hs,
    int iterations, int* d_best_count, double* d_best_H, cudaStream_t stream) {
    ransac_reduce_best_v3<<<1, 256, 0, stream>>>(
        d_counts, d_err_sums, d_Hs, iterations, d_best_count, d_best_H);
}

}  // namespace

bool run_stage5_ransac_with_buffers(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    float* d_ax, float* d_ay, float* d_bx, float* d_by,
    int* d_samples, int* d_counts, double* d_err_sums, double* d_Hs,
    int* d_best_count, double* d_best_H, cudaStream_t stream,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms) {
    return helper::run_ransac_on_buffers(
        ax, ay, bx, by, iterations, reproj_thresh, seed,
        d_ax, d_ay, d_bx, d_by, d_samples, d_counts, d_err_sums, d_Hs,
        d_best_count, d_best_H, stream,
        out_H, out_inliers, out_kernel_ms, out_h2d_ms, out_d2h_ms, out_cpu_refine_ms,
        launch_reduce_best_v3);
}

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
        launch_reduce_best_v3);
}

}  // namespace v3
