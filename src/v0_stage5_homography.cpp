/**
 * @file v0_stage5_homography.cpp
 * @brief V0 Stage 5 (CPU): RANSAC [R10] + Hartley-normalized 4-pt & all-inlier DLT +
 *        Levenberg-Marquardt nonlinear refinement [R11]. Also exports shared CPU
 *        refinement tail (`refine_homography_inliers_cpu`) and standalone unit-test solver.
 */

#include "v0_internal.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace v0 {
namespace {

void compute_norm_matrix(
    const std::vector<float>& xs, const std::vector<float>& ys,
    const int* indices, int count, double T[9]) {
    double mx = 0.0, my = 0.0;
    for (int k = 0; k < count; ++k) {
        const int idx = indices ? indices[k] : k;
        mx += xs[idx];
        my += ys[idx];
    }
    mx /= count;
    my /= count;

    double mean_dist = 0.0;
    for (int k = 0; k < count; ++k) {
        const int idx = indices ? indices[k] : k;
        const double dx = xs[idx] - mx;
        const double dy = ys[idx] - my;
        mean_dist += std::sqrt(dx * dx + dy * dy);
    }
    mean_dist /= count;
    const double s = (mean_dist > 1e-9) ? (std::sqrt(2.0) / mean_dist) : 1.0;

    T[0] = s;   T[1] = 0.0; T[2] = -s * mx;
    T[3] = 0.0; T[4] = s;   T[5] = -s * my;
    T[6] = 0.0; T[7] = 0.0; T[8] = 1.0;
}

inline void matmul_3x3(const double A[9], const double B[9], double C[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                           A[r * 3 + 1] * B[1 * 3 + c] +
                           A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

bool solve_linear_system_8x8(double A[8][9], double x[8]) {
    for (int col = 0; col < 8; ++col) {
        int piv = col;
        double max_v = std::fabs(A[col][col]);
        for (int r = col + 1; r < 8; ++r) {
            const double v = std::fabs(A[r][col]);
            if (v > max_v) {
                max_v = v;
                piv = r;
            }
        }
        if (max_v < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 9; ++c) {
                std::swap(A[col][c], A[piv][c]);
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

bool jacobi_smallest_eigvec_9x9(double M[9][9], double vec[9]) {
    double V[9][9];
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < 9; ++j) {
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }

    for (int sweep = 0; sweep < 35; ++sweep) {
        double off_norm = 0.0;
        for (int p = 0; p < 8; ++p) {
            for (int q = p + 1; q < 9; ++q) {
                off_norm += M[p][q] * M[p][q];
            }
        }
        if (off_norm < 1e-24) break;

        for (int p = 0; p < 8; ++p) {
            for (int q = p + 1; q < 9; ++q) {
                const double mpq = M[p][q];
                if (std::fabs(mpq) < 1e-18) continue;
                const double tau = (M[q][q] - M[p][p]) / (2.0 * mpq);
                const double t = (tau >= 0.0)
                                     ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                     : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                const double app = M[p][p], aqq = M[q][q];
                M[p][p] = app - t * mpq;
                M[q][q] = aqq + t * mpq;
                M[p][q] = M[q][p] = 0.0;

                for (int k = 0; k < 9; ++k) {
                    if (k != p && k != q) {
                        const double mkp = M[k][p], mkq = M[k][q];
                        M[k][p] = M[p][k] = c * mkp - s * mkq;
                        M[k][q] = M[q][k] = s * mkp + c * mkq;
                    }
                    const double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }

    int min_idx = 0;
    for (int i = 1; i < 9; ++i) {
        if (M[i][i] < M[min_idx][min_idx]) min_idx = i;
    }
    for (int i = 0; i < 9; ++i) vec[i] = V[i][min_idx];
    return true;
}

inline bool non_collinear_4(const float x[4], const float y[4]) {
    auto area2 = [](double x1, double y1, double x2, double y2, double x3, double y3) {
        return std::fabs((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1));
    };
    const double eps = 1e-2;
    return area2(x[0], y[0], x[1], y[1], x[2], y[2]) > eps &&
           area2(x[0], y[0], x[1], y[1], x[3], y[3]) > eps &&
           area2(x[0], y[0], x[2], y[2], x[3], y[3]) > eps &&
           area2(x[1], y[1], x[2], y[2], x[3], y[3]) > eps;
}

bool solve_homography_4pt(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    const int idx[4], double H[9]) {
    float ax4[4], ay4[4], bx4[4], by4[4];
    for (int k = 0; k < 4; ++k) {
        ax4[k] = ax[idx[k]]; ay4[k] = ay[idx[k]];
        bx4[k] = bx[idx[k]]; by4[k] = by[idx[k]];
    }
    if (!non_collinear_4(bx4, by4) || !non_collinear_4(ax4, ay4)) {
        return false;
    }

    double Ta[9], Tb[9];
    compute_norm_matrix(ax, ay, idx, 4, Ta);
    compute_norm_matrix(bx, by, idx, 4, Tb);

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
    if (!solve_linear_system_8x8(A, h8)) return false;

    const double Hn[9] = {h8[0], h8[1], h8[2], h8[3], h8[4], h8[5], h8[6], h8[7], 1.0};
    double Ta_inv[9], tmp[9];
    if (!invert_3x3(Ta, Ta_inv)) return false;
    matmul_3x3(Ta_inv, Hn, tmp);
    matmul_3x3(tmp, Tb, H);
    if (std::fabs(H[8]) < 1e-12) return false;
    const double inv_h8 = 1.0 / H[8];
    for (int i = 0; i < 9; ++i) H[i] *= inv_h8;
    return true;
}

bool solve_homography_dlt_all(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    const std::vector<int>& inliers, double H[9]) {
    const int n = static_cast<int>(inliers.size());
    if (n < 4) return false;

    double Ta[9], Tb[9];
    compute_norm_matrix(ax, ay, inliers.data(), n, Ta);
    compute_norm_matrix(bx, by, inliers.data(), n, Tb);

    double M[9][9] = {{0.0}};
    for (int k = 0; k < n; ++k) {
        const int id = inliers[k];
        const double xb = Tb[0] * bx[id] + Tb[2];
        const double yb = Tb[4] * by[id] + Tb[5];
        const double xa = Ta[0] * ax[id] + Ta[2];
        const double ya = Ta[4] * ay[id] + Ta[5];

        const double row1[9] = {-xb, -yb, -1.0, 0.0, 0.0, 0.0, xa * xb, xa * yb, xa};
        const double row2[9] = {0.0, 0.0, 0.0, -xb, -yb, -1.0, ya * xb, ya * yb, ya};

        for (int i = 0; i < 9; ++i) {
            for (int j = i; j < 9; ++j) {
                M[i][j] += row1[i] * row1[j] + row2[i] * row2[j];
            }
        }
    }
    for (int i = 0; i < 9; ++i) {
        for (int j = 0; j < i; ++j) M[i][j] = M[j][i];
    }

    double h[9];
    if (!jacobi_smallest_eigvec_9x9(M, h)) return false;

    double Ta_inv[9], tmp[9];
    if (!invert_3x3(Ta, Ta_inv)) return false;
    matmul_3x3(Ta_inv, h, tmp);
    matmul_3x3(tmp, Tb, H);
    if (std::fabs(H[8]) < 1e-12) return false;
    const double inv_h8 = 1.0 / H[8];
    for (int i = 0; i < 9; ++i) H[i] *= inv_h8;
    return true;
}

void refine_homography_lm(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    const std::vector<int>& inliers, double H[9]) {
    if (std::fabs(H[8]) < 1e-12) return;
    double p[8];
    for (int i = 0; i < 8; ++i) p[i] = H[i] / H[8];

    auto eval_cost = [&](const double params[8]) -> double {
        double err2 = 0.0;
        for (int id : inliers) {
            const double X = bx[id], Y = by[id];
            const double w = params[6] * X + params[7] * Y + 1.0;
            if (std::fabs(w) < 1e-8) return 1e30;
            const double u = (params[0] * X + params[1] * Y + params[2]) / w;
            const double v = (params[3] * X + params[4] * Y + params[5]) / w;
            const double dx = u - ax[id];
            const double dy = v - ay[id];
            err2 += dx * dx + dy * dy;
        }
        return err2;
    };

    double lambda = 1e-3;
    double cur_cost = eval_cost(p);

    for (int iter = 0; iter < 15; ++iter) {
        double JtJ[8][9] = {{0.0}};
        for (int id : inliers) {
            const double X = bx[id], Y = by[id];
            const double w = p[6] * X + p[7] * Y + 1.0;
            if (std::fabs(w) < 1e-8) continue;
            const double inv_w = 1.0 / w;
            const double u = (p[0] * X + p[1] * Y + p[2]) * inv_w;
            const double v = (p[3] * X + p[4] * Y + p[5]) * inv_w;
            const double rx = u - ax[id];
            const double ry = v - ay[id];

            const double jx[8] = {X * inv_w, Y * inv_w, inv_w, 0, 0, 0, -u * X * inv_w, -u * Y * inv_w};
            const double jy[8] = {0, 0, 0, X * inv_w, Y * inv_w, inv_w, -v * X * inv_w, -v * Y * inv_w};

            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 8; ++c) {
                    JtJ[r][c] += jx[r] * jx[c] + jy[r] * jy[c];
                }
                JtJ[r][8] -= (jx[r] * rx + jy[r] * ry);
            }
        }
        for (int i = 0; i < 8; ++i) {
            JtJ[i][i] += lambda * std::max(1.0, JtJ[i][i]);
        }

        double delta[8];
        if (!solve_linear_system_8x8(JtJ, delta)) {
            lambda *= 10.0;
            continue;
        }
        double p_try[8];
        double step2 = 0.0;
        for (int i = 0; i < 8; ++i) {
            p_try[i] = p[i] + delta[i];
            step2 += delta[i] * delta[i];
        }
        const double try_cost = eval_cost(p_try);
        if (try_cost < cur_cost) {
            std::copy(p_try, p_try + 8, p);
            cur_cost = try_cost;
            lambda = std::max(1e-7, lambda * 0.3);
            if (step2 < 1e-14) break;
        } else {
            lambda *= 10.0;
        }
    }

    for (int i = 0; i < 8; ++i) H[i] = p[i];
    H[8] = 1.0;
}

}  // namespace

bool estimate_homography_ransac_impl(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers, double* out_refine_ms) {
    const int n = static_cast<int>(ax.size());
    out_inliers = 0;
    if (out_refine_ms) *out_refine_ms = 0.0;
    if (n < 4) return false;

    const double thresh2 = static_cast<double>(reproj_thresh) * reproj_thresh;
    std::mt19937 rng(seed);

    double best_H[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int best_count = -1;
    double best_err_sum = 1e30;

    for (int iter = 0; iter < iterations; ++iter) {
        int idx[4];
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

        double H[9];
        if (!solve_homography_4pt(ax, ay, bx, by, idx, H)) continue;

        int count = 0;
        double err_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            const double w = H[6] * bx[j] + H[7] * by[j] + H[8];
            if (w <= 1e-6) continue;
            const double inv_w = 1.0 / w;
            const double px = (H[0] * bx[j] + H[1] * by[j] + H[2]) * inv_w;
            const double py = (H[3] * bx[j] + H[4] * by[j] + H[5]) * inv_w;
            const double dx = px - ax[j];
            const double dy = py - ay[j];
            const double d2 = dx * dx + dy * dy;
            if (d2 < thresh2) {
                ++count;
                err_sum += d2;
            }
        }

        if (count > best_count || (count == best_count && err_sum < best_err_sum)) {
            best_count = count;
            best_err_sum = err_sum;
            std::copy(H, H + 9, best_H);
        }
    }

    if (best_count < 4) return false;

    return refine_homography_inliers_cpu(
        ax, ay, bx, by, best_H, reproj_thresh, best_count,
        out_H, out_inliers, out_refine_ms);
}

}  // namespace v0

bool refine_homography_inliers_cpu(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    const double best_H[9], float reproj_thresh, int best_count,
    double out_H[9], int& out_inliers, double* out_refine_ms) {
    const int n = static_cast<int>(ax.size());
    out_inliers = 0;
    if (out_refine_ms) *out_refine_ms = 0.0;
    if (n < 4 || best_count < 4) return false;

    const double thresh2 = static_cast<double>(reproj_thresh) * reproj_thresh;

    auto t_ref_s = v0::Clock::now();
    std::vector<int> inliers;
    inliers.reserve(static_cast<size_t>(best_count));
    for (int j = 0; j < n; ++j) {
        const double w = best_H[6] * bx[j] + best_H[7] * by[j] + best_H[8];
        if (w <= 1e-6) continue;
        const double inv_w = 1.0 / w;
        const double px = (best_H[0] * bx[j] + best_H[1] * by[j] + best_H[2]) * inv_w;
        const double py = (best_H[3] * bx[j] + best_H[4] * by[j] + best_H[5]) * inv_w;
        const double dx = px - ax[j];
        const double dy = py - ay[j];
        if (dx * dx + dy * dy < thresh2) {
            inliers.push_back(j);
        }
    }

    double refined_H[9];
    bool accepted_refined = false;
    int ref_count = 0;
    if (v0::solve_homography_dlt_all(ax, ay, bx, by, inliers, refined_H)) {
        v0::refine_homography_lm(ax, ay, bx, by, inliers, refined_H);
        for (int j = 0; j < n; ++j) {
            const double w = refined_H[6] * bx[j] + refined_H[7] * by[j] + refined_H[8];
            if (w <= 1e-6) continue;
            const double inv_w = 1.0 / w;
            const double px = (refined_H[0] * bx[j] + refined_H[1] * by[j] + refined_H[2]) * inv_w;
            const double py = (refined_H[3] * bx[j] + refined_H[4] * by[j] + refined_H[5]) * inv_w;
            const double dx = px - ax[j];
            const double dy = py - ay[j];
            if (dx * dx + dy * dy < thresh2) ++ref_count;
        }
        if (ref_count >= best_count - 2) {
            accepted_refined = true;
        }
    }
    auto t_ref_e = v0::Clock::now();
    if (out_refine_ms) *out_refine_ms = v0::elapsed_ms(t_ref_s, t_ref_e);

    if (accepted_refined) {
        std::copy(refined_H, refined_H + 9, out_H);
        out_inliers = ref_count;
        return true;
    }

    std::copy(best_H, best_H + 9, out_H);
    out_inliers = best_count;
    return true;
}

bool estimate_homography_ransac_cpu(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers) {
    return v0::estimate_homography_ransac_impl(
        ax, ay, bx, by, iterations, reproj_thresh, seed, out_H, out_inliers, nullptr);
}
