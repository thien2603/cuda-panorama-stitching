/**
 * @file helper/ransac_eval.cuh
 * @brief Shared Stage 5 RANSAC 4-point sample generator, parallel hypothesis evaluation
 *        kernel, and host buffer/timing orchestrator parameterized by the best-model
 *        reducer kernel (V1 serial scan vs. V3 256-thread shared-memory tree reduction).
 */

#ifndef STITCH_HELPER_RANSAC_EVAL_CUH
#define STITCH_HELPER_RANSAC_EVAL_CUH

#include "cuda_utils.cuh"
#include "helper/math_device.cuh"
#include "helper/ransac_math.cuh"
#include "versions.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <random>
#include <vector>

namespace helper {

// Pre-generate exact same 4-point sample indices as V0 using mt19937(seed)
inline void generate_ransac_samples(int n_matches, int iterations, uint32_t seed,
                                    std::vector<int>& out_samples) {
    out_samples.resize(static_cast<size_t>(iterations) * 4u);
    std::mt19937 rng(seed);
    for (int iter = 0; iter < iterations; ++iter) {
        int* idx = &out_samples[static_cast<size_t>(iter) * 4u];
        for (int k = 0; k < 4; ++k) {
            bool dup;
            do {
                idx[k] = static_cast<int>(rng() % static_cast<uint32_t>(n_matches));
                dup = false;
                for (int prev = 0; prev < k; ++prev) {
                    if (idx[k] == idx[prev]) {
                        dup = true;
                        break;
                    }
                }
            } while (dup);
        }
    }
}

// 1 thread per RANSAC hypothesis: 4-pt DLT solve + full inlier scoring
static __global__ void ransac_eval_kernel(
    const float* __restrict__ ax,
    const float* __restrict__ ay,
    const float* __restrict__ bx,
    const float* __restrict__ by,
    int n_matches,
    const int* __restrict__ samples,
    int iterations,
    double thresh2,
    int* __restrict__ out_counts,
    double* __restrict__ out_err_sums,
    double* __restrict__ out_Hs) {
    const int iter = blockIdx.x * blockDim.x + threadIdx.x;
    if (iter >= iterations) return;

    int idx[4];
    const int base = iter * 4;
    idx[0] = samples[base + 0];
    idx[1] = samples[base + 1];
    idx[2] = samples[base + 2];
    idx[3] = samples[base + 3];

    double H[9];
    if (!d_solve_homography_4pt(ax, ay, bx, by, idx, H)) {
        out_counts[iter] = -1;
        out_err_sums[iter] = 1e30;
        return;
    }

    int count = 0;
    double err_sum = 0.0;
    for (int j = 0; j < n_matches; ++j) {
        const double w = H[6] * bx[j] + H[7] * by[j] + H[8];
        if (w <= 1e-6) continue;
        const double inv_w = 1.0 / w;
        const double px = (H[0] * bx[j] + H[1] * by[j] + H[2]) * inv_w;
        const double py = (H[3] * bx[j] + H[4] * by[j] + H[5]) * inv_w;
        const double dx = px - static_cast<double>(ax[j]);
        const double dy = py - static_cast<double>(ay[j]);
        const double d2 = dx * dx + dy * dy;
        if (d2 < thresh2) {
            ++count;
            err_sum += d2;
        }
    }

    out_counts[iter] = count;
    out_err_sums[iter] = err_sum;
    const size_t h_base = static_cast<size_t>(iter) * 9u;
    for (int k = 0; k < 9; ++k) {
        out_Hs[h_base + static_cast<size_t>(k)] = H[k];
    }
}

// Execute Stage 5 RANSAC on caller-provided GPU buffers using a pluggable reducer launcher
template <typename ReducerLaunchFn>
inline bool run_ransac_on_buffers(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    float* d_ax, float* d_ay, float* d_bx, float* d_by,
    int* d_samples, int* d_counts, double* d_err_sums, double* d_Hs,
    int* d_best_count, double* d_best_H, cudaStream_t stream,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms,
    ReducerLaunchFn&& launch_reducer) {
    const int n = static_cast<int>(ax.size());
    out_inliers = 0;
    if (out_kernel_ms) *out_kernel_ms = 0.0;
    if (out_h2d_ms) *out_h2d_ms = 0.0;
    if (out_d2h_ms) *out_d2h_ms = 0.0;
    if (out_cpu_refine_ms) *out_cpu_refine_ms = 0.0;
    if (n < 4 || iterations <= 0) return false;

    std::vector<int> h_samples;
    generate_ransac_samples(n, iterations, seed, h_samples);

    CudaTimer timer;
    timer.start(stream);
    CUDA_CHECK(cudaMemcpyAsync(d_ax, ax.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ay, ay.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_bx, bx.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_by, by.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_samples, h_samples.data(), static_cast<size_t>(iterations) * 4u * sizeof(int), cudaMemcpyHostToDevice, stream));
    const double h2d_ms = static_cast<double>(timer.stop(stream));
    if (out_h2d_ms) *out_h2d_ms = h2d_ms;

    const double thresh2 = static_cast<double>(reproj_thresh) * reproj_thresh;
    const int block_sz = 128;
    const int grid_sz = div_up(iterations, block_sz);

    timer.start(stream);
    ransac_eval_kernel<<<grid_sz, block_sz, 0, stream>>>(
        d_ax, d_ay, d_bx, d_by, n, d_samples, iterations, thresh2,
        d_counts, d_err_sums, d_Hs);
    CUDA_CHECK(cudaGetLastError());

    launch_reducer(d_counts, d_err_sums, d_Hs, iterations, d_best_count, d_best_H, stream);
    CUDA_CHECK(cudaGetLastError());
    const double kernel_ms = static_cast<double>(timer.stop(stream));
    if (out_kernel_ms) *out_kernel_ms = kernel_ms;

    int best_count = -1;
    double best_H[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    timer.start(stream);
    CUDA_CHECK(cudaMemcpyAsync(&best_count, d_best_count, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(best_H, d_best_H, 9u * sizeof(double), cudaMemcpyDeviceToHost, stream));
    const double d2h_ms = static_cast<double>(timer.stop(stream));
    if (out_d2h_ms) *out_d2h_ms = d2h_ms;

    if (best_count < 4) return false;

    return refine_homography_inliers_cpu(
        ax, ay, bx, by, best_H, reproj_thresh, best_count,
        out_H, out_inliers, out_cpu_refine_ms);
}

// Allocate temporary RANSAC device buffers, run Stage 5 with reducer, and free buffers
template <typename ReducerLaunchFn>
inline bool run_ransac_with_temp_buffers(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms,
    ReducerLaunchFn&& launch_reducer) {
    const int n = static_cast<int>(ax.size());
    if (n < 4 || iterations <= 0) {
        out_inliers = 0;
        if (out_kernel_ms) *out_kernel_ms = 0.0;
        if (out_h2d_ms) *out_h2d_ms = 0.0;
        if (out_d2h_ms) *out_d2h_ms = 0.0;
        if (out_cpu_refine_ms) *out_cpu_refine_ms = 0.0;
        return false;
    }

    float *d_ax = nullptr, *d_ay = nullptr, *d_bx = nullptr, *d_by = nullptr;
    int *d_samples = nullptr, *d_counts = nullptr, *d_best_count = nullptr;
    double *d_err_sums = nullptr, *d_Hs = nullptr, *d_best_H = nullptr;

    CUDA_CHECK(cudaMalloc(&d_ax, static_cast<size_t>(n) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ay, static_cast<size_t>(n) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bx, static_cast<size_t>(n) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_by, static_cast<size_t>(n) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_samples, static_cast<size_t>(iterations) * 4u * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_counts, static_cast<size_t>(iterations) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_err_sums, static_cast<size_t>(iterations) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Hs, static_cast<size_t>(iterations) * 9u * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_best_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_best_H, 9u * sizeof(double)));

    const bool ok = run_ransac_on_buffers(
        ax, ay, bx, by, iterations, reproj_thresh, seed,
        d_ax, d_ay, d_bx, d_by, d_samples, d_counts, d_err_sums, d_Hs,
        d_best_count, d_best_H, nullptr,
        out_H, out_inliers, out_kernel_ms, out_h2d_ms, out_d2h_ms, out_cpu_refine_ms,
        launch_reducer);

    CUDA_CHECK(cudaFree(d_ax));
    CUDA_CHECK(cudaFree(d_ay));
    CUDA_CHECK(cudaFree(d_bx));
    CUDA_CHECK(cudaFree(d_by));
    CUDA_CHECK(cudaFree(d_samples));
    CUDA_CHECK(cudaFree(d_counts));
    CUDA_CHECK(cudaFree(d_err_sums));
    CUDA_CHECK(cudaFree(d_Hs));
    CUDA_CHECK(cudaFree(d_best_count));
    CUDA_CHECK(cudaFree(d_best_H));
    return ok;
}

}  // namespace helper

#endif  // STITCH_HELPER_RANSAC_EVAL_CUH
