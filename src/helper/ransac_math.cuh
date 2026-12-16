/**
 * @file helper/ransac_math.cuh
 * @brief Shared Stage 5 device linear-algebra and Hartley-normalized 4-point DLT
 *        homography solver (Hartley & Zisserman, 2004), used by V1 and V3/V4.
 */

#ifndef STITCH_HELPER_RANSAC_MATH_CUH
#define STITCH_HELPER_RANSAC_MATH_CUH

#include <cuda_runtime.h>
#include <cmath>

namespace helper {

__device__ __forceinline__ double d_area2(
    double x1, double y1, double x2, double y2, double x3, double y3) {
    return fabs((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1));
}

__device__ __forceinline__ bool d_non_collinear_4(const float x[4], const float y[4]) {
    const double eps = 1e-2;
    return d_area2(x[0], y[0], x[1], y[1], x[2], y[2]) > eps &&
           d_area2(x[0], y[0], x[1], y[1], x[3], y[3]) > eps &&
           d_area2(x[0], y[0], x[2], y[2], x[3], y[3]) > eps &&
           d_area2(x[1], y[1], x[2], y[2], x[3], y[3]) > eps;
}

__device__ __forceinline__ void d_compute_norm_4(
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

__device__ __forceinline__ bool d_invert_3x3(const double H[9], double Hinv[9]) {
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

__device__ __forceinline__ void d_matmul_3x3(const double A[9], const double B[9], double C[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                           A[r * 3 + 1] * B[1 * 3 + c] +
                           A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

__device__ __forceinline__ bool d_solve_linear_8x8(double A[8][9], double x[8]) {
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

__device__ __forceinline__ bool d_solve_homography_4pt(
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

// Deterministic tie-break order: higher inlier count -> lower error sum -> lower iter index
__device__ __forceinline__ bool d_better_hypothesis(
    int c1, double e1, int i1, int c2, double e2, int i2) {
    if (c1 != c2) return c1 > c2;
    if (e1 != e2) return e1 < e2;
    return i1 < i2;
}

}  // namespace helper

#endif  // STITCH_HELPER_RANSAC_MATH_CUH
