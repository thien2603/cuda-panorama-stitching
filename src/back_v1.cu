/**
 * @file back_v1.cu
 * @brief V1 Basic CUDA Back-end (Stages 4-6): straightforward 1-thread-per-unit
 *        global-memory kernels with CUDA event timing and strict V0 parity.
 *
 *   Stage 4: bf_hamming_match_v1     — 1 thread / keypoint in A, __popc Hamming + Lowe ratio test
 *   Stage 5: ransac_eval_v1          — 1 thread / hypothesis (2000 trials, Hartley-norm 4-pt DLT)
 *            ransac_reduce_best_v1   — single-block reduction selecting best hypothesis
 *            + shared CPU all-inlier 9x9 DLT + 15-step LM refinement tail (D5)
 *   Stage 6: gain_comp_v1            — 2D grid (4px stride) overlap RGB gain compensation
 *            warp_blend_v1           — 1 thread / output pixel, inverse bilinear warp + feathering
 *
 * Authors: Group 12 — Thieu Quang Vinh (23127143)
 * External references:
 *   - E. Rublee et al., "ORB: an efficient alternative to SIFT or SURF", ICCV 2011.
 *   - R. Hartley & A. Zisserman, "Multiple View Geometry in Computer Vision", 2nd ed. (Normalized DLT).
 *   - R. Szeliski, "Computer Vision: Algorithms and Applications", 2nd ed., Springer, 2022.
 */

#include "common.h"
#include "cuda_utils.cuh"
#include "versions.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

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

// ============================================================================
// Stage 4 Kernel: Brute-Force Hamming Matching (__popc) + Lowe's Ratio Test
// Mapping: 1D grid, 128 threads/block, 1 thread = 1 keypoint in Image A
// ============================================================================

__global__ void bf_hamming_match_v1(
    const uint32_t* __restrict__ desc_a,
    const float* __restrict__ xa,
    const float* __restrict__ ya,
    int na,
    const uint32_t* __restrict__ desc_b,
    const float* __restrict__ xb,
    const float* __restrict__ yb,
    int nb,
    int max_hamming_dist,
    float ratio_threshold,
    GpuMatchV1* __restrict__ out_matches,
    int* __restrict__ out_count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= na) return;

    uint32_t da[8];
    const size_t base_a = static_cast<size_t>(i) * 8u;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        da[w] = desc_a[base_a + static_cast<size_t>(w)];
    }

    int best_d = 257;
    int second_d = 257;
    int best_j = -1;

    for (int j = 0; j < nb; ++j) {
        const size_t base_b = static_cast<size_t>(j) * 8u;
        int d = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            d += __popc(da[w] ^ desc_b[base_b + static_cast<size_t>(w)]);
        }
        if (d < best_d) {
            second_d = best_d;
            best_d = d;
            best_j = j;
        } else if (d < second_d) {
            second_d = d;
        }
    }

    if (best_j >= 0 &&
        best_d <= max_hamming_dist &&
        static_cast<float>(best_d) < ratio_threshold * static_cast<float>(second_d)) {
        const int slot = atomicAdd(out_count, 1);
        GpuMatchV1 m;
        m.idx_a = i;
        m.idx_b = best_j;
        m.dist = best_d;
        m.ax = xa[i];
        m.ay = ya[i];
        m.bx = xb[best_j];
        m.by = yb[best_j];
        out_matches[slot] = m;
    }
}

// ============================================================================
// Stage 5 Device Math + Kernels: RANSAC 4-pt Hartley-Normalized DLT
// Mapping: 1D grid, 128 threads/block, 1 thread = 1 RANSAC hypothesis
// ============================================================================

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
    double mx = 0.25 * (static_cast<double>(xs[0]) + xs[1] + xs[2] + xs[3]);
    double my = 0.25 * (static_cast<double>(ys[0]) + ys[1] + ys[2] + ys[3]);
    double mean_dist = 0.0;
    for (int k = 0; k < 4; ++k) {
        double dx = static_cast<double>(xs[k]) - mx;
        double dy = static_cast<double>(ys[k]) - my;
        mean_dist += sqrt(dx * dx + dy * dy);
    }
    mean_dist *= 0.25;
    double s = (mean_dist > 1e-9) ? (1.4142135623730950488 / mean_dist) : 1.0;

    T[0] = s;   T[1] = 0.0; T[2] = -s * mx;
    T[3] = 0.0; T[4] = s;   T[5] = -s * my;
    T[6] = 0.0; T[7] = 0.0; T[8] = 1.0;
}

__device__ inline bool d_invert_3x3(const double H[9], double Hinv[9]) {
    double a00 = H[0], a01 = H[1], a02 = H[2];
    double a10 = H[3], a11 = H[4], a12 = H[5];
    double a20 = H[6], a21 = H[7], a22 = H[8];

    double c00 = a11 * a22 - a12 * a21;
    double c01 = a02 * a21 - a01 * a22;
    double c02 = a01 * a12 - a02 * a11;
    double c10 = a12 * a20 - a10 * a22;
    double c11 = a00 * a22 - a02 * a20;
    double c12 = a02 * a10 - a00 * a12;
    double c20 = a10 * a21 - a11 * a20;
    double c21 = a01 * a20 - a00 * a21;
    double c22 = a00 * a11 - a01 * a10;

    double det = a00 * c00 + a01 * c10 + a02 * c20;
    if (fabs(det) < 1e-14) return false;
    double inv_det = 1.0 / det;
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
            double v = fabs(A[r][col]);
            if (v > max_v) {
                max_v = v;
                piv = r;
            }
        }
        if (max_v < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 9; ++c) {
                double tmp = A[col][c];
                A[col][c] = A[piv][c];
                A[piv][c] = tmp;
            }
        }
        double inv_diag = 1.0 / A[col][col];
        for (int c = col; c < 9; ++c) A[col][c] *= inv_diag;
        for (int r = 0; r < 8; ++r) {
            if (r == col) continue;
            double f = A[r][col];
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
        ax4[k] = ax[idx[k]];
        ay4[k] = ay[idx[k]];
        bx4[k] = bx[idx[k]];
        by4[k] = by[idx[k]];
    }
    if (!d_non_collinear_4(bx4, by4) || !d_non_collinear_4(ax4, ay4)) {
        return false;
    }

    double Ta[9], Tb[9];
    d_compute_norm_4(ax4, ay4, Ta);
    d_compute_norm_4(bx4, by4, Tb);

    double A[8][9];
    for (int k = 0; k < 4; ++k) {
        double xb = Tb[0] * bx4[k] + Tb[2];
        double yb = Tb[4] * by4[k] + Tb[5];
        double xa = Ta[0] * ax4[k] + Ta[2];
        double ya = Ta[4] * ay4[k] + Ta[5];

        int r0 = 2 * k;
        A[r0][0] = -xb; A[r0][1] = -yb; A[r0][2] = -1.0;
        A[r0][3] = 0.0; A[r0][4] = 0.0; A[r0][5] = 0.0;
        A[r0][6] = xa * xb; A[r0][7] = xa * yb; A[r0][8] = -xa;

        int r1 = 2 * k + 1;
        A[r1][0] = 0.0; A[r1][1] = 0.0; A[r1][2] = 0.0;
        A[r1][3] = -xb; A[r1][4] = -yb; A[r1][5] = -1.0;
        A[r1][6] = ya * xb; A[r1][7] = ya * yb; A[r1][8] = -ya;
    }

    double h8[8];
    if (!d_solve_linear_8x8(A, h8)) return false;

    double Hn[9] = {h8[0], h8[1], h8[2], h8[3], h8[4], h8[5], h8[6], h8[7], 1.0};
    double Ta_inv[9], tmp[9];
    if (!d_invert_3x3(Ta, Ta_inv)) return false;
    d_matmul_3x3(Ta_inv, Hn, tmp);
    d_matmul_3x3(tmp, Tb, H);
    if (fabs(H[8]) < 1e-12) return false;
    double inv_h8 = 1.0 / H[8];
    for (int i = 0; i < 9; ++i) H[i] *= inv_h8;
    return true;
}

__global__ void ransac_eval_v1(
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
        double w = H[6] * bx[j] + H[7] * by[j] + H[8];
        if (w <= 1e-6) continue;
        double inv_w = 1.0 / w;
        double px = (H[0] * bx[j] + H[1] * by[j] + H[2]) * inv_w;
        double py = (H[3] * bx[j] + H[4] * by[j] + H[5]) * inv_w;
        double dx = px - static_cast<double>(ax[j]);
        double dy = py - static_cast<double>(ay[j]);
        double d2 = dx * dx + dy * dy;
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

__device__ inline bool d_better_hypothesis(
    int c1, double e1, int i1, int c2, double e2, int i2) {
    if (c1 != c2) return c1 > c2;
    if (e1 != e2) return e1 < e2;
    return i1 < i2;
}

__global__ void ransac_reduce_best_v1(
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
        int c = counts[i];
        double e = err_sums[i];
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
            int c2 = s_cnt[tid + stride];
            double e2 = s_err[tid + stride];
            int i2 = s_idx[tid + stride];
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

// ============================================================================
// Stage 6 Kernels: Gain Compensation (4px grid reduction) + Inverse Bilinear Warp
// Mapping: 2D grid of 16x16 thread blocks
// ============================================================================

__device__ inline float d_clamp_f(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ inline float d_edge_feather_weight(float x, float y, int w, int h) {
    float wx = fminf(x + 1.0f, static_cast<float>(w) - x) / (0.5f * static_cast<float>(w));
    float wy = fminf(y + 1.0f, static_cast<float>(h) - y) / (0.5f * static_cast<float>(h));
    float weight = fminf(wx, wy);
    return d_clamp_f(weight, 1e-4f, 1.0f);
}

__global__ void gain_comp_v1(
    const uint8_t* __restrict__ img_a, int wa, int ha,
    const uint8_t* __restrict__ img_b, int wb, int hb,
    const double* __restrict__ H_inv,
    unsigned long long* __restrict__ out_accum) {
    __shared__ unsigned int s_acc[7];
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 7) s_acc[tid] = 0u;
    __syncthreads();

    const int ax = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int ay = (blockIdx.y * blockDim.y + threadIdx.y) * 4;

    if (ax < wa && ay < ha) {
        double bw = H_inv[6] * ax + H_inv[7] * ay + H_inv[8];
        if (bw > 1e-5) {
            double bx = (H_inv[0] * ax + H_inv[1] * ay + H_inv[2]) / bw;
            double by = (H_inv[3] * ax + H_inv[4] * ay + H_inv[5]) / bw;
            if (bx >= 0.0 && bx <= static_cast<double>(wb - 1) &&
                by >= 0.0 && by <= static_cast<double>(hb - 1)) {
                int bxi = static_cast<int>(bx + 0.5);
                int byi = static_cast<int>(by + 0.5);
                size_t ia = (static_cast<size_t>(ay) * wa + ax) * 3u;
                size_t ib = (static_cast<size_t>(byi) * wb + bxi) * 3u;
                atomicAdd(&s_acc[0], static_cast<unsigned int>(img_a[ia + 0]));
                atomicAdd(&s_acc[1], static_cast<unsigned int>(img_a[ia + 1]));
                atomicAdd(&s_acc[2], static_cast<unsigned int>(img_a[ia + 2]));
                atomicAdd(&s_acc[3], static_cast<unsigned int>(img_b[ib + 0]));
                atomicAdd(&s_acc[4], static_cast<unsigned int>(img_b[ib + 1]));
                atomicAdd(&s_acc[5], static_cast<unsigned int>(img_b[ib + 2]));
                atomicAdd(&s_acc[6], 1u);
            }
        }
    }
    __syncthreads();

    if (tid < 7 && s_acc[tid] > 0u) {
        atomicAdd(&out_accum[tid], static_cast<unsigned long long>(s_acc[tid]));
    }
}

__global__ void warp_blend_v1(
    const uint8_t* __restrict__ img_a, int wa, int ha,
    const uint8_t* __restrict__ img_b, int wb, int hb,
    const double* __restrict__ H_inv,
    int off_x, int off_y,
    int out_w, int out_h,
    float gain0, float gain1, float gain2,
    uint8_t* __restrict__ out_pano) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= out_w || cy >= out_h) return;

    const size_t io = (static_cast<size_t>(cy) * out_w + cx) * 3u;
    const int ax = cx + off_x;
    const int ay = cy + off_y;
    const bool in_a = (ax >= 0 && ax < wa && ay >= 0 && ay < ha);

    double bw = H_inv[6] * ax + H_inv[7] * ay + H_inv[8];
    double bx = 0.0, by = 0.0;
    bool in_b = false;
    if (bw > 1e-5) {
        double inv_bw = 1.0 / bw;
        bx = (H_inv[0] * ax + H_inv[1] * ay + H_inv[2]) * inv_bw;
        by = (H_inv[3] * ax + H_inv[4] * ay + H_inv[5]) * inv_bw;
        in_b = (bx >= 0.0 && bx <= static_cast<double>(wb - 1) &&
                by >= 0.0 && by <= static_cast<double>(hb - 1));
    }

    if (!in_a && !in_b) {
        out_pano[io + 0] = 0;
        out_pano[io + 1] = 0;
        out_pano[io + 2] = 0;
        return;
    }

    if (in_a && !in_b) {
        const size_t ia = (static_cast<size_t>(ay) * wa + ax) * 3u;
        out_pano[io + 0] = img_a[ia + 0];
        out_pano[io + 1] = img_a[ia + 1];
        out_pano[io + 2] = img_a[ia + 2];
        return;
    }

    // Bilinear sample Image B from global memory
    int x0 = static_cast<int>(bx);
    int y0 = static_cast<int>(by);
    int x1 = (x0 + 1 < wb) ? (x0 + 1) : (wb - 1);
    int y1 = (y0 + 1 < hb) ? (y0 + 1) : (hb - 1);
    float fx = static_cast<float>(bx - x0);
    float fy = static_cast<float>(by - y0);

    const size_t i00 = (static_cast<size_t>(y0) * wb + x0) * 3u;
    const size_t i10 = (static_cast<size_t>(y0) * wb + x1) * 3u;
    const size_t i01 = (static_cast<size_t>(y1) * wb + x0) * 3u;
    const size_t i11 = (static_cast<size_t>(y1) * wb + x1) * 3u;

    const float gains[3] = {gain0, gain1, gain2};
    float cb[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v0 = img_b[i00 + c] + fx * (static_cast<float>(img_b[i10 + c]) - img_b[i00 + c]);
        float v1 = img_b[i01 + c] + fx * (static_cast<float>(img_b[i11 + c]) - img_b[i01 + c]);
        cb[c] = d_clamp_f((v0 + fy * (v1 - v0)) * gains[c], 0.0f, 255.0f);
    }

    if (!in_a) {
        out_pano[io + 0] = static_cast<uint8_t>(cb[0] + 0.5f);
        out_pano[io + 1] = static_cast<uint8_t>(cb[1] + 0.5f);
        out_pano[io + 2] = static_cast<uint8_t>(cb[2] + 0.5f);
    } else {
        float w_a = d_edge_feather_weight(static_cast<float>(ax), static_cast<float>(ay), wa, ha);
        float w_b = d_edge_feather_weight(static_cast<float>(bx), static_cast<float>(by), wb, hb);
        float inv_sum = 1.0f / (w_a + w_b);
        const size_t ia = (static_cast<size_t>(ay) * wa + ax) * 3u;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float ca_val = static_cast<float>(img_a[ia + c]);
            float blended = (w_a * ca_val + w_b * cb[c]) * inv_sum;
            int iv = static_cast<int>(blended + 0.5f);
            out_pano[io + c] = static_cast<uint8_t>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
        }
    }
}

}  // namespace

// ============================================================================
// Standalone Stage-5 GPU RANSAC Entry Point (also invoked by --unit-test-ransac)
// ============================================================================

bool estimate_homography_ransac_gpu_v1(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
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

    // Pre-generate exact same 4-point sample indices as V0 using mt19937(seed) (D4)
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

    float *d_ax = nullptr, *d_ay = nullptr, *d_bx = nullptr, *d_by = nullptr;
    int* d_samples = nullptr;
    int* d_counts = nullptr;
    double* d_err_sums = nullptr;
    double* d_Hs = nullptr;
    int* d_best_count = nullptr;
    double* d_best_H = nullptr;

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

    CudaTimer timer;
    timer.start();
    CUDA_CHECK(cudaMemcpy(d_ax, ax.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ay, ay.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bx, bx.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_by, by.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_samples, h_samples.data(), static_cast<size_t>(iterations) * 4u * sizeof(int), cudaMemcpyHostToDevice));
    double h2d_ms = static_cast<double>(timer.stop());
    if (out_h2d_ms) *out_h2d_ms = h2d_ms;

    const double thresh2 = static_cast<double>(reproj_thresh) * reproj_thresh;
    const int block_sz = 128;
    const int grid_sz = (iterations + block_sz - 1) / block_sz;

    timer.start();
    ransac_eval_v1<<<grid_sz, block_sz>>>(
        d_ax, d_ay, d_bx, d_by, n, d_samples, iterations, thresh2,
        d_counts, d_err_sums, d_Hs);
    CUDA_CHECK(cudaGetLastError());

    ransac_reduce_best_v1<<<1, 256>>>(
        d_counts, d_err_sums, d_Hs, iterations, d_best_count, d_best_H);
    CUDA_CHECK(cudaGetLastError());
    double kernel_ms = static_cast<double>(timer.stop());
    if (out_kernel_ms) *out_kernel_ms = kernel_ms;

    int best_count = -1;
    double best_H[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    timer.start();
    CUDA_CHECK(cudaMemcpy(&best_count, d_best_count, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(best_H, d_best_H, 9u * sizeof(double), cudaMemcpyDeviceToHost));
    double d2h_ms = static_cast<double>(timer.stop());
    if (out_d2h_ms) *out_d2h_ms = d2h_ms;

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

    if (best_count < 4) return false;

    // Shared CPU refinement tail (all-inlier 9x9 DLT + 15-step LM, D5)
    return refine_homography_inliers_cpu(
        ax, ay, bx, by, best_H, reproj_thresh, best_count,
        out_H, out_inliers, out_cpu_refine_ms);
}

// ============================================================================
// V1 Back-end Entry Point (Stages 4-6)
// ============================================================================

void back_v1(
    const ImageRGB& img_a, const ImageRGB& img_b,
    const DeviceFeatures& fa, const DeviceFeatures& fb,
    const StitchConfig& cfg, StitchResult& res) {
    res.kp_a = fa.n;
    res.kp_b = fb.n;
    res.good_matches = 0;
    res.inliers = 0;
    res.success = false;

    CudaTimer timer;

    // ------------------------------------------------------------------------
    // Stage 4: Brute-Force Hamming Matching (__popc) + Lowe's Ratio Test
    // ------------------------------------------------------------------------
    std::vector<GpuMatchV1> h_matches;
    double s4_kernel_ms = 0.0;
    if (fa.n > 0 && fb.n >= 2) {
        GpuMatchV1* d_matches = nullptr;
        int* d_match_count = nullptr;
        CUDA_CHECK(cudaMalloc(&d_matches, static_cast<size_t>(fa.n) * sizeof(GpuMatchV1)));
        CUDA_CHECK(cudaMalloc(&d_match_count, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_match_count, 0, sizeof(int)));

        const int block_s4 = 128;
        const int grid_s4 = (fa.n + block_s4 - 1) / block_s4;
        timer.start();
        bf_hamming_match_v1<<<grid_s4, block_s4>>>(
            fa.desc, fa.x, fa.y, fa.n,
            fb.desc, fb.x, fb.y, fb.n,
            cfg.max_hamming_dist, cfg.ratio_threshold,
            d_matches, d_match_count);
        CUDA_CHECK(cudaGetLastError());
        s4_kernel_ms = static_cast<double>(timer.stop());

        int h_count = 0;
        timer.start();
        CUDA_CHECK(cudaMemcpy(&h_count, d_match_count, sizeof(int), cudaMemcpyDeviceToHost));
        if (h_count > 0) {
            h_matches.resize(static_cast<size_t>(h_count));
            CUDA_CHECK(cudaMemcpy(
                h_matches.data(), d_matches,
                static_cast<size_t>(h_count) * sizeof(GpuMatchV1),
                cudaMemcpyDeviceToHost));
        }
        res.timings.d2h_transfer_ms += static_cast<double>(timer.stop());

        CUDA_CHECK(cudaFree(d_matches));
        CUDA_CHECK(cudaFree(d_match_count));

        // Sort by idx_a ascending for exact match-order parity with V0 (D4)
        std::sort(h_matches.begin(), h_matches.end(),
                  [](const GpuMatchV1& a, const GpuMatchV1& b) {
                      return a.idx_a < b.idx_a;
                  });
    }
    res.good_matches = static_cast<int>(h_matches.size());
    res.timings.stage4_match_ms = s4_kernel_ms;
    res.timings.total_kernel_ms += s4_kernel_ms;

    // ------------------------------------------------------------------------
    // Stage 5: GPU RANSAC + Shared CPU DLT/LM Refinement (D5)
    // ------------------------------------------------------------------------
    std::vector<float> ax(h_matches.size()), ay(h_matches.size());
    std::vector<float> bx(h_matches.size()), by(h_matches.size());
    for (size_t i = 0; i < h_matches.size(); ++i) {
        ax[i] = h_matches[i].ax;
        ay[i] = h_matches[i].ay;
        bx[i] = h_matches[i].bx;
        by[i] = h_matches[i].by;
    }

    const float scaled_thresh = cfg.base_ransac_thresh * (static_cast<float>(img_a.width) / 1280.0f);
    double s5_kernel_ms = 0.0, s5_h2d_ms = 0.0, s5_d2h_ms = 0.0, s5_refine_ms = 0.0;
    bool h_ok = estimate_homography_ransac_gpu_v1(
        ax, ay, bx, by, cfg.ransac_iterations, scaled_thresh, cfg.ransac_seed,
        res.H, res.inliers,
        &s5_kernel_ms, &s5_h2d_ms, &s5_d2h_ms, &s5_refine_ms);

    res.timings.stage5_homography_ms = s5_kernel_ms + s5_refine_ms;
    res.timings.stage5_cpu_refine_ms = s5_refine_ms;
    res.timings.h2d_transfer_ms += s5_h2d_ms;
    res.timings.d2h_transfer_ms += s5_d2h_ms;
    res.timings.total_kernel_ms += s5_kernel_ms;

    // ------------------------------------------------------------------------
    // Stage 6: Canvas Bounds Check, Gain Compensation, Inverse Bilinear Warp
    // ------------------------------------------------------------------------
    double H_inv[9];
    bool bounds_ok = false;
    int off_x = 0, off_y = 0, out_w = 0, out_h = 0;

    if (h_ok && res.inliers >= 6 && invert_3x3(res.H, H_inv)) {
        const double corners_b[4][2] = {
            {0.0, 0.0},
            {static_cast<double>(img_b.width - 1), 0.0},
            {static_cast<double>(img_b.width - 1), static_cast<double>(img_b.height - 1)},
            {0.0, static_cast<double>(img_b.height - 1)},
        };
        double min_x = 0.0, min_y = 0.0;
        double max_x = static_cast<double>(img_a.width - 1);
        double max_y = static_cast<double>(img_a.height - 1);
        bool all_front = true;
        for (int i = 0; i < 4; ++i) {
            double px, py, pw;
            project_point(res.H, corners_b[i][0], corners_b[i][1], px, py, pw);
            if (pw <= 0.05) {
                all_front = false;
                break;
            }
            min_x = std::min(min_x, px);
            min_y = std::min(min_y, py);
            max_x = std::max(max_x, px);
            max_y = std::max(max_y, py);
        }
        if (all_front) {
            off_x = static_cast<int>(std::floor(min_x));
            off_y = static_cast<int>(std::floor(min_y));
            out_w = static_cast<int>(std::ceil(max_x)) - off_x + 1;
            out_h = static_cast<int>(std::ceil(max_y)) - off_y + 1;
            const int max_allowed_w = 3 * (img_a.width + img_b.width);
            const int max_allowed_h = 3 * std::max(img_a.height, img_b.height);
            if (out_w > 0 && out_h > 0 && out_w <= max_allowed_w && out_h <= max_allowed_h) {
                bounds_ok = true;
            }
        }
    }

    if (!bounds_ok) {
        res.panorama = img_a;
        res.success = false;
        res.message = h_ok ? "Degenerate homography or canvas out of bounds"
                           : "Insufficient inliers for homography";
        res.timings.stage6_warp_blend_ms = 0.0;
        return;
    }

    const size_t bytes_a = img_a.data.size();
    const size_t bytes_b = img_b.data.size();
    const size_t bytes_out = static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3u;

    uint8_t *d_img_a = nullptr, *d_img_b = nullptr, *d_out = nullptr;
    double* d_H_inv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_img_a, bytes_a));
    CUDA_CHECK(cudaMalloc(&d_img_b, bytes_b));
    CUDA_CHECK(cudaMalloc(&d_H_inv, 9u * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out, bytes_out));

    timer.start();
    CUDA_CHECK(cudaMemcpy(d_img_a, img_a.data.data(), bytes_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_img_b, img_b.data.data(), bytes_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H_inv, H_inv, 9u * sizeof(double), cudaMemcpyHostToDevice));
    res.timings.h2d_transfer_ms += static_cast<double>(timer.stop());

    float gain[3] = {1.0f, 1.0f, 1.0f};
    double s6_kernel_ms = 0.0;

    if (cfg.enable_gain_comp) {
        unsigned long long* d_accum = nullptr;
        CUDA_CHECK(cudaMalloc(&d_accum, 7u * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_accum, 0, 7u * sizeof(unsigned long long)));

        const int gw = (img_a.width + 3) / 4;
        const int gh = (img_a.height + 3) / 4;
        dim3 block_g(16, 16);
        dim3 grid_g((gw + 15) / 16, (gh + 15) / 16);

        timer.start();
        gain_comp_v1<<<grid_g, block_g>>>(
            d_img_a, img_a.width, img_a.height,
            d_img_b, img_b.width, img_b.height,
            d_H_inv, d_accum);
        CUDA_CHECK(cudaGetLastError());
        s6_kernel_ms += static_cast<double>(timer.stop());

        unsigned long long h_accum[7] = {0};
        timer.start();
        CUDA_CHECK(cudaMemcpy(h_accum, d_accum, 7u * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        res.timings.d2h_transfer_ms += static_cast<double>(timer.stop());
        CUDA_CHECK(cudaFree(d_accum));

        if (h_accum[6] >= 100ull) {
            for (int c = 0; c < 3; ++c) {
                if (h_accum[3 + c] > 0ull) {
                    float r = static_cast<float>(static_cast<double>(h_accum[c]) /
                                                 static_cast<double>(h_accum[3 + c]));
                    gain[c] = (r < 0.80f) ? 0.80f : ((r > 1.25f) ? 1.25f : r);
                }
            }
        }
    }

    dim3 block_w(16, 16);
    dim3 grid_w((out_w + 15) / 16, (out_h + 15) / 16);
    timer.start();
    warp_blend_v1<<<grid_w, block_w>>>(
        d_img_a, img_a.width, img_a.height,
        d_img_b, img_b.width, img_b.height,
        d_H_inv, off_x, off_y, out_w, out_h,
        gain[0], gain[1], gain[2],
        d_out);
    CUDA_CHECK(cudaGetLastError());
    s6_kernel_ms += static_cast<double>(timer.stop());

    res.panorama.width = out_w;
    res.panorama.height = out_h;
    res.panorama.data.resize(bytes_out);
    timer.start();
    CUDA_CHECK(cudaMemcpy(res.panorama.data.data(), d_out, bytes_out, cudaMemcpyDeviceToHost));
    res.timings.d2h_transfer_ms += static_cast<double>(timer.stop());

    CUDA_CHECK(cudaFree(d_img_a));
    CUDA_CHECK(cudaFree(d_img_b));
    CUDA_CHECK(cudaFree(d_H_inv));
    CUDA_CHECK(cudaFree(d_out));

    res.timings.stage6_warp_blend_ms = s6_kernel_ms;
    res.timings.total_kernel_ms += s6_kernel_ms;
    res.success = true;
    res.message = "OK";
}

REGISTER_BACK_VERSION(1, back_v1)
REGISTER_RANSAC_VERSION(1, estimate_homography_ransac_gpu_v1)
