/**
 * @file v3/stage5_homography.cu
 * @brief V3 Stage 5 (Algorithmic Parallelism — Parallel Tree Reduction [R19]):
 *        Replaces V1's single-thread serial global scan `ransac_find_best_v1<<<1,1>>>`
 *        with a 256-thread shared-memory tree reduction `ransac_reduce_best_v3<<<1,256>>>`
 *        preserving exact tie-breaking (higher count -> lower error -> lower iter index).
 */

#include "internal.cuh"

#include <cmath>
#include <random>

namespace v3 {
namespace {

__device__ inline double d_area2(
    double x1, double y1, double x2, double y2, double x3, double y3) {
    return fabs((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1));
}

__device__ inline bool d_non_collinear_4(const float x[4], const float y[4]) {
    const double eps = 1e-2;
    return d_area2(x[0], y[0], x[1], y[1], x[2], y[2]) > eps &&
           d_area2(x[0], y[0], x[1], y[1], x[3], y[3]) > eps &&
           d_area2(x[0], y[0], x[2], y[2], x[3], y[3]) > eps &&
           d_area2(x[1], y[1], x[2], y[2], x[3], y[3]) > eps;
}

__device__ inline void d_compute_norm_4(
    const float xs[4], const float ys[4], double T[9]) {
    const double mx = 0.25 * (static_cast<double>(xs[0]) + xs[1] + xs[2] + xs[3]);
    const double my = 0.25 * (static_cast<double>(ys[0]) + ys[1] + ys[2] + ys[3]);
    double mean_dist = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double dx = static_cast<double>(xs[k]) - mx;
        const double dy = static_cast<double>(ys[k]) - my;
        mean_dist += sqrt(dx * dx + dy * dy);
    }
    mean_dist *= 0.25;
    const double s = (mean_dist > 1e-9) ? (sqrt(2.0) / mean_dist) : 1.0;

    T[0] = s;   T[1] = 0.0; T[2] = -s * mx;
    T[3] = 0.0; T[4] = s;   T[5] = -s * my;
    T[6] = 0.0; T[7] = 0.0; T[8] = 1.0;
}

__device__ inline bool d_invert_3x3(const double H[9], double Hinv[9]) {
    const double a00 = H[0], a01 = H[1], a02 = H[2];
    const double a10 = H[3], a11 = H[4], a12 = H[5];
    const double a20 = H[6], a21 = H[7], a22 = H[8];

    const double c00 = a11 * a22 - a12 * a21;
    const double c01 = a02 * a21 - a01 * a22;
    const double c02 = a01 * a12 - a02 * a11;
    const double c10 = a12 * a20 - a10 * a22;
    const double c11 = a00 * a22 - a02 * a20;
    const double c12 = a02 * a10 - a00 * a12;
    const double c20 = a10 * a21 - a11 * a20;
    const double c21 = a01 * a20 - a00 * a21;
    const double c22 = a00 * a11 - a01 * a10;

    const double det = a00 * c00 + a01 * c10 + a02 * c20;
    if (fabs(det) < 1e-14) return false;
    const double inv_det = 1.0 / det;
    Hinv[0] = c00 * inv_det; Hinv[1] = c01 * inv_det; Hinv[2] = c02 * inv_det;
    Hinv[3] = c10 * inv_det; Hinv[4] = c11 * inv_det; Hinv[5] = c12 * inv_det;
    Hinv[6] = c20 * inv_det; Hinv[7] = c21 * inv_det; Hinv[8] = c22 * inv_det;
    return true;
}

__device__ inline void d_matmul_3x3(const double A[9], const double B[9], double C[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                           A[r * 3 + 1] * B[1 * 3 + c] +
                           A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

__device__ inline bool d_solve_linear_8x8(double A[8][9], double x[8]) {
    for (int col = 0; col < 8; ++col) {
        int piv = col;
        double max_v = fabs(A[col][col]);
        for (int r = col + 1; r < 8; ++r) {
            const double v = fabs(A[r][col]);
            if (v > max_v) {
                max_v = v;
                piv = r;
            }
        }
        if (max_v < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 9; ++c) {
                const double tmp = A[col][c];
                A[col][c] = A[piv][c];
                A[piv][c] = tmp;
            }
        }
        const double inv_diag = 1.0 / A[col][col];
        for (int c = col; c < 9; ++c) A[col][c] *= inv_diag;
        for (int r = 0; r < 8; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            if (f == 0.0) continue;
            for (int c = col; c < 9; ++c) {
                A[r][c] -= f * A[col][c];
            }
        }
    }
    for (int i = 0; i < 8; ++i) x[i] = A[i][8];
    return true;
}

__device__ inline bool d_solve_homography_4pt(
    const float* __restrict__ ax,
    const float* __restrict__ ay,
    const float* __restrict__ bx,
    const float* __restrict__ by,
    const int idx[4],
    double H[9]) {
    float ax4[4], ay4[4], bx4[4], by4[4];
    for (int k = 0; k < 4; ++k) {
        ax4[k] = ax[idx[k]]; ay4[k] = ay[idx[k]];
        bx4[k] = bx[idx[k]]; by4[k] = by[idx[k]];
    }
    if (!d_non_collinear_4(bx4, by4) || !d_non_collinear_4(ax4, ay4)) {
        return false;
    }

    double Ta[9], Tb[9];
    d_compute_norm_4(ax4, ay4, Ta);
    d_compute_norm_4(bx4, by4, Tb);

    double A[8][9];
    for (int k = 0; k < 4; ++k) {
        const double xb = Tb[0] * bx4[k] + Tb[2];
        const double yb = Tb[4] * by4[k] + Tb[5];
        const double xa = Ta[0] * ax4[k] + Ta[2];
        const double ya = Ta[4] * ay4[k] + Ta[5];

        const int r0 = 2 * k;
        A[r0][0] = -xb; A[r0][1] = -yb; A[r0][2] = -1.0;
        A[r0][3] = 0.0; A[r0][4] = 0.0; A[r0][5] = 0.0;
        A[r0][6] = xa * xb; A[r0][7] = xa * yb; A[r0][8] = -xa;

        const int r1 = 2 * k + 1;
        A[r1][0] = 0.0; A[r1][1] = 0.0; A[r1][2] = 0.0;
        A[r1][3] = -xb; A[r1][4] = -yb; A[r1][5] = -1.0;
        A[r1][6] = ya * xb; A[r1][7] = ya * yb; A[r1][8] = -ya;
    }

    double h8[8];
    if (!d_solve_linear_8x8(A, h8)) return false;

    const double Hn[9] = {h8[0], h8[1], h8[2], h8[3], h8[4], h8[5], h8[6], h8[7], 1.0};
    double Ta_inv[9], tmp[9];
    if (!d_invert_3x3(Ta, Ta_inv)) return false;
    d_matmul_3x3(Ta_inv, Hn, tmp);
    d_matmul_3x3(tmp, Tb, H);
    if (fabs(H[8]) < 1e-12) return false;
    const double inv_h8 = 1.0 / H[8];
    for (int i = 0; i < 9; ++i) H[i] *= inv_h8;
    return true;
}

__global__ void ransac_eval_v3(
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

__device__ __forceinline__ bool d_better_hypothesis(
    int c1, double e1, int i1, int c2, double e2, int i2) {
    if (c1 != c2) return c1 > c2;
    if (e1 != e2) return e1 < e2;
    return i1 < i2;
}

// Parallel shared-memory tree reduction [R19] (256 threads, O(log2 256) = 8 steps)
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
        if (d_better_hypothesis(c, e, i, best_c, best_e, best_i)) {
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
            if (d_better_hypothesis(c2, e2, i2, s_cnt[tid], s_err[tid], s_idx[tid])) {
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
    const int n = static_cast<int>(ax.size());
    out_inliers = 0;
    if (out_kernel_ms) *out_kernel_ms = 0.0;
    if (out_h2d_ms) *out_h2d_ms = 0.0;
    if (out_d2h_ms) *out_d2h_ms = 0.0;
    if (out_cpu_refine_ms) *out_cpu_refine_ms = 0.0;
    if (n < 4 || iterations <= 0) return false;

    std::vector<int> h_samples(static_cast<size_t>(iterations) * 4u);
    std::mt19937 rng(seed);
    for (int iter = 0; iter < iterations; ++iter) {
        int* idx = &h_samples[static_cast<size_t>(iter) * 4u];
        for (int k = 0; k < 4; ++k) {
            bool dup;
            do {
                idx[k] = static_cast<int>(rng() % static_cast<uint32_t>(n));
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
    const int grid_sz = (iterations + block_sz - 1) / block_sz;

    timer.start(stream);
    ransac_eval_v3<<<grid_sz, block_sz, 0, stream>>>(
        d_ax, d_ay, d_bx, d_by, n, d_samples, iterations, thresh2,
        d_counts, d_err_sums, d_Hs);
    CUDA_CHECK(cudaGetLastError());

    ransac_reduce_best_v3<<<1, 256, 0, stream>>>(
        d_counts, d_err_sums, d_Hs, iterations, d_best_count, d_best_H);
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

bool run_stage5_ransac(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms) {
    const int n = static_cast<int>(ax.size());
    if (n < 4 || iterations <= 0) {
        out_inliers = 0;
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

    const bool ok = run_stage5_ransac_with_buffers(
        ax, ay, bx, by, iterations, reproj_thresh, seed,
        d_ax, d_ay, d_bx, d_by, d_samples, d_counts, d_err_sums, d_Hs,
        d_best_count, d_best_H, nullptr,
        out_H, out_inliers, out_kernel_ms, out_h2d_ms, out_d2h_ms, out_cpu_refine_ms);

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

}  // namespace v3
