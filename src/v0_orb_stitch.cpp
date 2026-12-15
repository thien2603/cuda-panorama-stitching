/**
 * @file v0_orb_stitch.cpp
 * @brief V0: Single-threaded sequential C++11 panorama stitching pipeline.
 *
 * Implements all 6 stages cleanly without multithreading or hand-written SIMD:
 *   Stage 1: Preprocessing (BT.601 grayscale + 6-level Gaussian pyramid, 7x7 separable blur)
 *   Stage 2: Keypoint detection (FAST-9 + Harris corner score + 3x3 NMS + 8x5 grid-stratified Top-K + IC orientation)
 *   Stage 3: Description (256-bit rotated BRIEF binary descriptor)
 *   Stage 4: Matching (Brute-force Hamming distance + Lowe's ratio test)
 *   Stage 5: Homography estimation (RANSAC + Hartley-normalized 4-pt DLT + all-inlier DLT + LM refinement)
 *   Stage 6: Warping and blending (Gain compensation + inverse bilinear warp + analytic edge feathering)
 *
 * Authors: Group 12 — Tran Danh Thien (23127120), Thieu Quang Vinh (23127143)
 * External references:
 *   - E. Rublee et al., "ORB: an efficient alternative to SIFT or SURF", ICCV 2011.
 *   - E. Rosten & T. Drummond, "Machine learning for high-speed corner detection", ECCV 2006 (FAST-9).
 *   - R. Hartley & A. Zisserman, "Multiple View Geometry in Computer Vision", 2nd ed. (Normalized DLT).
 */

#include "versions.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::high_resolution_clock;

inline double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

template <typename T>
inline T clamp_val(T v, T lo, T hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

struct PyramidLevel {
    int w = 0;
    int h = 0;
    float scale = 1.0f;
    std::vector<uint8_t> raw;
    std::vector<uint8_t> smooth;
};

// ============================================================================
// Stage 1: Preprocessing (Grayscale + 7x7 Separable Gaussian + Pyramid)
// ============================================================================

void rgb_to_gray(const ImageRGB& src, std::vector<uint8_t>& gray) {
    const int n = src.width * src.height;
    gray.resize(static_cast<size_t>(n));
    const uint8_t* p = src.data.data();
    for (int i = 0; i < n; ++i) {
        // ITU-R BT.601 luma formula [R1]: Y = 0.299 R + 0.587 G + 0.114 B
        const float r = static_cast<float>(p[3 * i + 0]);
        const float g = static_cast<float>(p[3 * i + 1]);
        const float b = static_cast<float>(p[3 * i + 2]);
        const int y = static_cast<int>(0.299f * r + 0.587f * g + 0.114f * b + 0.5f);
        gray[i] = static_cast<uint8_t>(clamp_val(y, 0, 255));
    }
}

void gaussian_blur_7x7_separable(
    const uint8_t* src, uint8_t* dst, int w, int h, std::vector<float>& tmp) {
    // Compute 1D Gaussian weights directly from G(t) = exp(-t^2 / (2*sigma^2)) [R3]
    float k[2 * GAUSSIAN_RADIUS + 1];
    compute_gaussian_kernel_1d(GAUSSIAN_SIGMA, GAUSSIAN_RADIUS, k);
    tmp.resize(static_cast<size_t>(w) * static_cast<size_t>(h));

    // Horizontal pass
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = src + y * w;
        float* out_row = tmp.data() + y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int t = -GAUSSIAN_RADIUS; t <= GAUSSIAN_RADIUS; ++t) {
                int xx = clamp_val(x + t, 0, w - 1);
                acc += k[t + GAUSSIAN_RADIUS] * static_cast<float>(row[xx]);
            }
            out_row[x] = acc;
        }
    }

    // Vertical pass
    for (int y = 0; y < h; ++y) {
        uint8_t* out_row = dst + y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int t = -GAUSSIAN_RADIUS; t <= GAUSSIAN_RADIUS; ++t) {
                int yy = clamp_val(y + t, 0, h - 1);
                acc += k[t + GAUSSIAN_RADIUS] * tmp[yy * w + x];
            }
            int iv = static_cast<int>(acc + 0.5f);
            out_row[x] = static_cast<uint8_t>(clamp_val(iv, 0, 255));
        }
    }
}

void downsample_bilinear(
    const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
    const float rx = static_cast<float>(sw) / static_cast<float>(dw);
    const float ry = static_cast<float>(sh) / static_cast<float>(dh);
    for (int y = 0; y < dh; ++y) {
        float sy = (static_cast<float>(y) + 0.5f) * ry - 0.5f;
        sy = clamp_val(sy, 0.0f, static_cast<float>(sh - 1));
        int y0 = static_cast<int>(sy);
        int y1 = std::min(y0 + 1, sh - 1);
        float fy = sy - static_cast<float>(y0);

        const uint8_t* r0 = src + y0 * sw;
        const uint8_t* r1 = src + y1 * sw;
        uint8_t* out = dst + y * dw;
        for (int x = 0; x < dw; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * rx - 0.5f;
            sx = clamp_val(sx, 0.0f, static_cast<float>(sw - 1));
            int x0 = static_cast<int>(sx);
            int x1 = std::min(x0 + 1, sw - 1);
            float fx = sx - static_cast<float>(x0);

            float v00 = static_cast<float>(r0[x0]);
            float v10 = static_cast<float>(r0[x1]);
            float v01 = static_cast<float>(r1[x0]);
            float v11 = static_cast<float>(r1[x1]);
            float v0 = v00 + fx * (v10 - v00);
            float v1 = v01 + fx * (v11 - v01);
            int iv = static_cast<int>(v0 + fy * (v1 - v0) + 0.5f);
            out[x] = static_cast<uint8_t>(clamp_val(iv, 0, 255));
        }
    }
}

void build_pyramid(
    const ImageRGB& img, const StitchConfig& cfg, std::vector<PyramidLevel>& pyr) {
    pyr.resize(static_cast<size_t>(cfg.num_levels));
    std::vector<float> scratch;

    // Level 0
    pyr[0].w = img.width;
    pyr[0].h = img.height;
    pyr[0].scale = 1.0f;
    rgb_to_gray(img, pyr[0].raw);
    pyr[0].smooth.resize(pyr[0].raw.size());
    gaussian_blur_7x7_separable(
        pyr[0].raw.data(), pyr[0].smooth.data(), pyr[0].w, pyr[0].h, scratch);

    // Higher levels
    double inv_scale = 1.0;
    for (int l = 1; l < cfg.num_levels; ++l) {
        inv_scale /= static_cast<double>(cfg.scale_factor);
        int lw = std::max(64, static_cast<int>(std::round(img.width * inv_scale)));
        int lh = std::max(48, static_cast<int>(std::round(img.height * inv_scale)));
        pyr[l].w = lw;
        pyr[l].h = lh;
        pyr[l].scale = static_cast<float>(img.width) / static_cast<float>(lw);
        pyr[l].raw.resize(static_cast<size_t>(lw) * static_cast<size_t>(lh));
        pyr[l].smooth.resize(static_cast<size_t>(lw) * static_cast<size_t>(lh));

        downsample_bilinear(
            pyr[l - 1].smooth.data(), pyr[l - 1].w, pyr[l - 1].h,
            pyr[l].raw.data(), lw, lh);
        gaussian_blur_7x7_separable(
            pyr[l].raw.data(), pyr[l].smooth.data(), lw, lh, scratch);
    }
}

// ============================================================================
// Stage 2: FAST-9 + Harris Corner Score + 3x3 NMS + Grid Top-K + Orientation
// ============================================================================

inline bool is_fast9_corner(const uint8_t* img, int w, int x, int y, int thresh) {
    static const int dx[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
    static const int dy[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};

    const int c = static_cast<int>(img[y * w + x]);
    const int hi_t = c + thresh;
    const int lo_t = c - thresh;

    // Quick 4-compass rejection test (0, 4, 8, 12)
    int c0 = img[(y + dy[0]) * w + (x + dx[0])];
    int c4 = img[(y + dy[4]) * w + (x + dx[4])];
    int c8 = img[(y + dy[8]) * w + (x + dx[8])];
    int c12 = img[(y + dy[12]) * w + (x + dx[12])];

    int n_hi = (c0 > hi_t) + (c4 > hi_t) + (c8 > hi_t) + (c12 > hi_t);
    int n_lo = (c0 < lo_t) + (c4 < lo_t) + (c8 < lo_t) + (c12 < lo_t);
    if (n_hi < 3 && n_lo < 3) return false;

    // Check if >= 9 contiguous pixels on the 16-pixel circle are brighter or darker [R4].
    // Scan 16 + 8 = 24 steps with wrap-around so arcs crossing index 15 -> 0 are caught.
    int run_hi = 0;
    int run_lo = 0;
    for (int k = 0; k < 16 + 8; ++k) {
        const int idx = k & 15;
        const int v = static_cast<int>(img[(y + dy[idx]) * w + (x + dx[idx])]);
        run_hi = (v > hi_t) ? (run_hi + 1) : 0;
        run_lo = (v < lo_t) ? (run_lo + 1) : 0;
        if (run_hi >= 9 || run_lo >= 9) return true;
    }
    return false;
}

inline float harris_score_5x5(const uint8_t* img, int w, int x, int y, float harris_k) {
    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        const uint8_t* r_prev = img + (y + dy - 1) * w;
        const uint8_t* r_curr = img + (y + dy) * w;
        const uint8_t* r_next = img + (y + dy + 1) * w;
        for (int dx = -2; dx <= 2; ++dx) {
            int xx = x + dx;
            float ix = 0.5f * (static_cast<float>(r_curr[xx + 1]) - static_cast<float>(r_curr[xx - 1]));
            float iy = 0.5f * (static_cast<float>(r_next[xx]) - static_cast<float>(r_prev[xx]));
            sxx += ix * ix;
            syy += iy * iy;
            sxy += ix * iy;
        }
    }
    float det = sxx * syy - sxy * sxy;
    float tr = sxx + syy;
    return det - harris_k * tr * tr;
}

inline float compute_ic_angle(const uint8_t* smooth, int w, int x, int y) {
    // Intensity centroid moments over circular ORB patch (radius = 15 -> 31x31 patch) [R6, R8]
    const int r2 = ORB_PATCH_RADIUS * ORB_PATCH_RADIUS;
    float m10 = 0.0f;
    float m01 = 0.0f;
    for (int dy = -ORB_PATCH_RADIUS; dy <= ORB_PATCH_RADIUS; ++dy) {
        const uint8_t* row = smooth + (y + dy) * w;
        const int max_dx = static_cast<int>(std::sqrt(static_cast<float>(r2 - dy * dy)));
        for (int dx = -max_dx; dx <= max_dx; ++dx) {
            float val = static_cast<float>(row[x + dx]);
            m10 += static_cast<float>(dx) * val;
            m01 += static_cast<float>(dy) * val;
        }
    }
    return std::atan2(m01, m10);
}

void detect_keypoints(
    const std::vector<PyramidLevel>& pyr,
    const StitchConfig& cfg,
    std::vector<Keypoint>& out_kps) {
    out_kps.clear();
    const int L = static_cast<int>(pyr.size());

    // Allocate keypoint budget per level proportional to level area
    double total_area = 0.0;
    for (int l = 0; l < L; ++l) {
        total_area += static_cast<double>(pyr[l].w) * pyr[l].h;
    }
    std::vector<int> level_quota(L, 0);
    int assigned = 0;
    for (int l = 0; l < L; ++l) {
        double frac = (static_cast<double>(pyr[l].w) * pyr[l].h) / total_area;
        level_quota[l] = std::max(10, static_cast<int>(std::round(cfg.max_keypoints * frac)));
        assigned += level_quota[l];
    }
    level_quota[0] += (cfg.max_keypoints - assigned);

    const int border = cfg.border_margin;
    const int grid_x = 8;
    const int grid_y = 5;
    const int num_cells = grid_x * grid_y;

    std::vector<float> score_map;
    std::vector<std::vector<Keypoint>> cells(num_cells);

    for (int l = 0; l < L; ++l) {
        const int w = pyr[l].w;
        const int h = pyr[l].h;
        if (w <= 2 * border + 4 || h <= 2 * border + 4) continue;

        score_map.assign(static_cast<size_t>(w) * static_cast<size_t>(h), 0.0f);
        const uint8_t* raw = pyr[l].raw.data();

        // Pass 1: FAST-9 + Harris response
        for (int y = border; y < h - border; ++y) {
            for (int x = border; x < w - border; ++x) {
                if (is_fast9_corner(raw, w, x, y, cfg.fast_threshold)) {
                    float r = harris_score_5x5(raw, w, x, y, cfg.harris_k);
                    if (r > 0.0f) {
                        score_map[y * w + x] = r;
                    }
                }
            }
        }

        // Pass 2: 3x3 Non-Maximum Suppression + Spatial Bucketing
        for (int c = 0; c < num_cells; ++c) cells[c].clear();
        const int avail_w = w - 2 * border;
        const int avail_h = h - 2 * border;

        for (int y = border; y < h - border; ++y) {
            const float* rm = score_map.data() + (y - 1) * w;
            const float* r0 = score_map.data() + y * w;
            const float* rp = score_map.data() + (y + 1) * w;
            for (int x = border; x < w - border; ++x) {
                float s = r0[x];
                if (s <= 0.0f) continue;
                if (s > rm[x - 1] && s > rm[x] && s > rm[x + 1] &&
                    s > r0[x - 1] && s >= r0[x + 1] &&
                    s >= rp[x - 1] && s >= rp[x] && s >= rp[x + 1]) {
                    int gx = std::min(grid_x - 1, ((x - border) * grid_x) / avail_w);
                    int gy = std::min(grid_y - 1, ((y - border) * grid_y) / avail_h);
                    Keypoint kp;
                    kp.lx = static_cast<float>(x);
                    kp.ly = static_cast<float>(y);
                    kp.x = kp.lx * pyr[l].scale;
                    kp.y = kp.ly * pyr[l].scale;
                    kp.score = s;
                    kp.level = l;
                    cells[gy * grid_x + gx].push_back(kp);
                }
            }
        }

        // Pass 3: Grid-stratified Top-K selection
        int quota = level_quota[l];
        int per_cell = std::max(1, (quota + num_cells - 1) / num_cells);
        std::vector<Keypoint> level_kept;
        std::vector<Keypoint> overflow;
        level_kept.reserve(static_cast<size_t>(quota));

        auto by_score_desc = [](const Keypoint& a, const Keypoint& b) {
            return a.score > b.score;
        };

        for (int c = 0; c < num_cells; ++c) {
            auto& bucket = cells[c];
            if (bucket.empty()) continue;
            std::sort(bucket.begin(), bucket.end(), by_score_desc);
            int take = std::min(per_cell, static_cast<int>(bucket.size()));
            for (int i = 0; i < take; ++i) {
                level_kept.push_back(bucket[i]);
            }
            for (size_t i = static_cast<size_t>(take); i < bucket.size(); ++i) {
                overflow.push_back(bucket[i]);
            }
        }

        if (static_cast<int>(level_kept.size()) > quota) {
            std::sort(level_kept.begin(), level_kept.end(), by_score_desc);
            level_kept.resize(static_cast<size_t>(quota));
        } else if (static_cast<int>(level_kept.size()) < quota && !overflow.empty()) {
            int need = quota - static_cast<int>(level_kept.size());
            if (static_cast<int>(overflow.size()) > need) {
                std::partial_sort(overflow.begin(), overflow.begin() + need, overflow.end(), by_score_desc);
                overflow.resize(static_cast<size_t>(need));
            }
            level_kept.insert(level_kept.end(), overflow.begin(), overflow.end());
        }

        // Pass 4: Intensity centroid orientation for selected keypoints
        const uint8_t* smooth = pyr[l].smooth.data();
        for (auto& kp : level_kept) {
            kp.angle = compute_ic_angle(
                smooth, w, static_cast<int>(kp.lx), static_cast<int>(kp.ly));
            out_kps.push_back(kp);
        }
    }

    // Canonical deterministic ordering across V0 and GPU V1..V4 (D4):
    // (level asc, score desc, y asc, x asc)
    std::sort(out_kps.begin(), out_kps.end(), [](const Keypoint& a, const Keypoint& b) {
        if (a.level != b.level) return a.level < b.level;
        if (a.score != b.score) return a.score > b.score;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
}

// ============================================================================
// Stage 3: Rotated BRIEF 256-bit Binary Descriptors
// ============================================================================

void compute_descriptors(
    const std::vector<PyramidLevel>& pyr,
    const std::vector<Keypoint>& kps,
    const int8_t pattern[256][4],
    std::vector<Descriptor256>& out_desc) {
    out_desc.resize(kps.size());
    for (size_t i = 0; i < kps.size(); ++i) {
        const Keypoint& kp = kps[i];
        const PyramidLevel& lvl = pyr[kp.level];
        const uint8_t* img = lvl.smooth.data();
        const int w = lvl.w;
        const int h = lvl.h;

        float ca = std::cos(kp.angle);
        float sa = std::sin(kp.angle);
        float cx = kp.lx;
        float cy = kp.ly;

        Descriptor256& d = out_desc[i];
        for (int word = 0; word < 8; ++word) {
            uint32_t bits = 0u;
            int base = word * 32;
            for (int bit = 0; bit < 32; ++bit) {
                const int8_t* p = pattern[base + bit];
                int rx1 = static_cast<int>(std::lround(cx + ca * p[0] - sa * p[1]));
                int ry1 = static_cast<int>(std::lround(cy + sa * p[0] + ca * p[1]));
                int rx2 = static_cast<int>(std::lround(cx + ca * p[2] - sa * p[3]));
                int ry2 = static_cast<int>(std::lround(cy + sa * p[2] + ca * p[3]));

                rx1 = clamp_val(rx1, 0, w - 1);
                ry1 = clamp_val(ry1, 0, h - 1);
                rx2 = clamp_val(rx2, 0, w - 1);
                ry2 = clamp_val(ry2, 0, h - 1);

                uint8_t v1 = img[ry1 * w + rx1];
                uint8_t v2 = img[ry2 * w + rx2];
                if (v1 < v2) {
                    bits |= (1u << bit);
                }
            }
            d.words[word] = bits;
        }
    }
}

// ============================================================================
// Stage 4: Brute-Force Hamming Matching + Lowe's Ratio Test
// ============================================================================

inline int popcount32(uint32_t v) {
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    v = (v + (v >> 4)) & 0x0F0F0F0Fu;
    return static_cast<int>((v * 0x01010101u) >> 24);
}

inline int hamming_256(const Descriptor256& a, const Descriptor256& b) {
    int dist = 0;
    for (int w = 0; w < 8; ++w) {
        dist += popcount32(a.words[w] ^ b.words[w]);
    }
    return dist;
}

void match_descriptors(
    const std::vector<Descriptor256>& desc_a,
    const std::vector<Descriptor256>& desc_b,
    const StitchConfig& cfg,
    std::vector<Match>& out_matches) {
    out_matches.clear();
    if (desc_a.empty() || desc_b.size() < 2) return;

    out_matches.reserve(desc_a.size() / 4);
    const int nb = static_cast<int>(desc_b.size());

    for (size_t i = 0; i < desc_a.size(); ++i) {
        int best_d = 257;
        int second_d = 257;
        int best_j = -1;

        for (int j = 0; j < nb; ++j) {
            int d = hamming_256(desc_a[i], desc_b[j]);
            if (d < best_d) {
                second_d = best_d;
                best_d = d;
                best_j = j;
            } else if (d < second_d) {
                second_d = d;
            }
        }

        if (best_j >= 0 &&
            best_d <= cfg.max_hamming_dist &&
            static_cast<float>(best_d) < cfg.ratio_threshold * static_cast<float>(second_d)) {
            Match m;
            m.idx_a = static_cast<int>(i);
            m.idx_b = best_j;
            m.dist = best_d;
            out_matches.push_back(m);
        }
    }
}

// ============================================================================
// Stage 5: RANSAC + Hartley-Normalized DLT + Levenberg-Marquardt Refinement
// ============================================================================

void compute_norm_matrix(
    const std::vector<float>& xs, const std::vector<float>& ys,
    const int* indices, int count, double T[9]) {
    double mx = 0.0, my = 0.0;
    for (int k = 0; k < count; ++k) {
        int idx = indices ? indices[k] : k;
        mx += xs[idx];
        my += ys[idx];
    }
    mx /= count;
    my /= count;

    double mean_dist = 0.0;
    for (int k = 0; k < count; ++k) {
        int idx = indices ? indices[k] : k;
        double dx = xs[idx] - mx;
        double dy = ys[idx] - my;
        mean_dist += std::sqrt(dx * dx + dy * dy);
    }
    mean_dist /= count;
    double s = (mean_dist > 1e-9) ? (std::sqrt(2.0) / mean_dist) : 1.0;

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
            double v = std::fabs(A[r][col]);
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
                double mpq = M[p][q];
                if (std::fabs(mpq) < 1e-18) continue;
                double tau = (M[q][q] - M[p][p]) / (2.0 * mpq);
                double t = (tau >= 0.0)
                               ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                               : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;

                double app = M[p][p], aqq = M[q][q];
                M[p][p] = app - t * mpq;
                M[q][q] = aqq + t * mpq;
                M[p][q] = M[q][p] = 0.0;

                for (int k = 0; k < 9; ++k) {
                    if (k != p && k != q) {
                        double mkp = M[k][p], mkq = M[k][q];
                        M[k][p] = M[p][k] = c * mkp - s * mkq;
                        M[k][q] = M[q][k] = s * mkp + c * mkq;
                    }
                    double vkp = V[k][p], vkq = V[k][q];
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

inline bool non_collinear_4(
    const float x[4], const float y[4]) {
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
    if (!solve_linear_system_8x8(A, h8)) return false;

    double Hn[9] = {h8[0], h8[1], h8[2], h8[3], h8[4], h8[5], h8[6], h8[7], 1.0};
    double Ta_inv[9], tmp[9];
    if (!invert_3x3(Ta, Ta_inv)) return false;
    matmul_3x3(Ta_inv, Hn, tmp);
    matmul_3x3(tmp, Tb, H);
    if (std::fabs(H[8]) < 1e-12) return false;
    double inv_h8 = 1.0 / H[8];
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
        int id = inliers[k];
        double xb = Tb[0] * bx[id] + Tb[2];
        double yb = Tb[4] * by[id] + Tb[5];
        double xa = Ta[0] * ax[id] + Ta[2];
        double ya = Ta[4] * ay[id] + Ta[5];

        double row1[9] = {-xb, -yb, -1.0, 0.0, 0.0, 0.0, xa * xb, xa * yb, xa};
        double row2[9] = {0.0, 0.0, 0.0, -xb, -yb, -1.0, ya * xb, ya * yb, ya};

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
    double inv_h8 = 1.0 / H[8];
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
            double X = bx[id], Y = by[id];
            double w = params[6] * X + params[7] * Y + 1.0;
            if (std::fabs(w) < 1e-8) return 1e30;
            double u = (params[0] * X + params[1] * Y + params[2]) / w;
            double v = (params[3] * X + params[4] * Y + params[5]) / w;
            double dx = u - ax[id];
            double dy = v - ay[id];
            err2 += dx * dx + dy * dy;
        }
        return err2;
    };

    double lambda = 1e-3;
    double cur_cost = eval_cost(p);

    for (int iter = 0; iter < 15; ++iter) {
        double JtJ[8][9] = {{0.0}};  // normal equations augmented with -J^T * r
        for (int id : inliers) {
            double X = bx[id], Y = by[id];
            double w = p[6] * X + p[7] * Y + 1.0;
            if (std::fabs(w) < 1e-8) continue;
            double inv_w = 1.0 / w;
            double u = (p[0] * X + p[1] * Y + p[2]) * inv_w;
            double v = (p[3] * X + p[4] * Y + p[5]) * inv_w;
            double rx = u - ax[id];
            double ry = v - ay[id];

            double jx[8] = {X * inv_w, Y * inv_w, inv_w, 0, 0, 0, -u * X * inv_w, -u * Y * inv_w};
            double jy[8] = {0, 0, 0, X * inv_w, Y * inv_w, inv_w, -v * X * inv_w, -v * Y * inv_w};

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
        double try_cost = eval_cost(p_try);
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

bool estimate_homography_ransac_cpu_impl(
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
            double w = H[6] * bx[j] + H[7] * by[j] + H[8];
            if (w <= 1e-6) continue;
            double inv_w = 1.0 / w;
            double px = (H[0] * bx[j] + H[1] * by[j] + H[2]) * inv_w;
            double py = (H[3] * bx[j] + H[4] * by[j] + H[5]) * inv_w;
            double dx = px - ax[j];
            double dy = py - ay[j];
            double d2 = dx * dx + dy * dy;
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

    // Collect final consensus inliers, recompute Normalized DLT over all inliers,
    // and polish with Levenberg-Marquardt.
    return refine_homography_inliers_cpu(
        ax, ay, bx, by, best_H, reproj_thresh, best_count,
        out_H, out_inliers, out_refine_ms);
}

}  // namespace

// Shared Stage-5 CPU refinement tail (D5) used by both V0 and GPU V1..V4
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

    auto t_ref_s = Clock::now();
    std::vector<int> inliers;
    inliers.reserve(static_cast<size_t>(best_count));
    for (int j = 0; j < n; ++j) {
        double w = best_H[6] * bx[j] + best_H[7] * by[j] + best_H[8];
        if (w <= 1e-6) continue;
        double inv_w = 1.0 / w;
        double px = (best_H[0] * bx[j] + best_H[1] * by[j] + best_H[2]) * inv_w;
        double py = (best_H[3] * bx[j] + best_H[4] * by[j] + best_H[5]) * inv_w;
        double dx = px - ax[j];
        double dy = py - ay[j];
        if (dx * dx + dy * dy < thresh2) {
            inliers.push_back(j);
        }
    }

    double refined_H[9];
    bool accepted_refined = false;
    int ref_count = 0;
    if (solve_homography_dlt_all(ax, ay, bx, by, inliers, refined_H)) {
        refine_homography_lm(ax, ay, bx, by, inliers, refined_H);
        // Verify refined H keeps at least as many inliers
        for (int j = 0; j < n; ++j) {
            double w = refined_H[6] * bx[j] + refined_H[7] * by[j] + refined_H[8];
            if (w <= 1e-6) continue;
            double inv_w = 1.0 / w;
            double px = (refined_H[0] * bx[j] + refined_H[1] * by[j] + refined_H[2]) * inv_w;
            double py = (refined_H[3] * bx[j] + refined_H[4] * by[j] + refined_H[5]) * inv_w;
            double dx = px - ax[j];
            double dy = py - ay[j];
            if (dx * dx + dy * dy < thresh2) ++ref_count;
        }
        if (ref_count >= best_count - 2) {
            accepted_refined = true;
        }
    }
    auto t_ref_e = Clock::now();
    if (out_refine_ms) *out_refine_ms = elapsed_ms(t_ref_s, t_ref_e);

    if (accepted_refined) {
        std::copy(refined_H, refined_H + 9, out_H);
        out_inliers = ref_count;
        return true;
    }

    std::copy(best_H, best_H + 9, out_H);
    out_inliers = best_count;
    return true;
}

// Exposed publicly for standalone Stage-5 verification
bool estimate_homography_ransac_cpu(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers) {
    return estimate_homography_ransac_cpu_impl(
        ax, ay, bx, by, iterations, reproj_thresh, seed, out_H, out_inliers, nullptr);
}

namespace {

// ============================================================================
// Stage 6: Canvas Bounds, Gain Compensation, Inverse Bilinear Warp & Feathering
// ============================================================================

inline float edge_feather_weight(float x, float y, int w, int h) {
    float wx = std::min(x + 1.0f, static_cast<float>(w) - x) / (0.5f * static_cast<float>(w));
    float wy = std::min(y + 1.0f, static_cast<float>(h) - y) / (0.5f * static_cast<float>(h));
    float weight = std::min(wx, wy);
    return clamp_val(weight, 1e-4f, 1.0f);
}

bool warp_and_blend(
    const ImageRGB& img_a, const ImageRGB& img_b,
    const double H[9], bool enable_gain_comp, ImageRGB& out_pano) {
    double H_inv[9];
    if (!invert_3x3(H, H_inv)) return false;

    const double corners_b[4][2] = {
        {0.0, 0.0},
        {static_cast<double>(img_b.width - 1), 0.0},
        {static_cast<double>(img_b.width - 1), static_cast<double>(img_b.height - 1)},
        {0.0, static_cast<double>(img_b.height - 1)},
    };

    double min_x = 0.0;
    double min_y = 0.0;
    double max_x = static_cast<double>(img_a.width - 1);
    double max_y = static_cast<double>(img_a.height - 1);

    for (int i = 0; i < 4; ++i) {
        double px, py, pw;
        project_point(H, corners_b[i][0], corners_b[i][1], px, py, pw);
        if (pw <= 0.05) return false;
        min_x = std::min(min_x, px);
        min_y = std::min(min_y, py);
        max_x = std::max(max_x, px);
        max_y = std::max(max_y, py);
    }

    int off_x = static_cast<int>(std::floor(min_x));
    int off_y = static_cast<int>(std::floor(min_y));
    int out_w = static_cast<int>(std::ceil(max_x)) - off_x + 1;
    int out_h = static_cast<int>(std::ceil(max_y)) - off_y + 1;

    // Guard against runaway canvas allocation on extreme projective failure
    const int max_allowed_w = 3 * (img_a.width + img_b.width);
    const int max_allowed_h = 3 * std::max(img_a.height, img_b.height);
    if (out_w <= 0 || out_h <= 0 || out_w > max_allowed_w || out_h > max_allowed_h) {
        return false;
    }

    // Optional per-channel overlap gain compensation (sampled every 4px)
    float gain[3] = {1.0f, 1.0f, 1.0f};
    if (enable_gain_comp) {
        double sum_a[3] = {0.0, 0.0, 0.0};
        double sum_b[3] = {0.0, 0.0, 0.0};
        int overlap_cnt = 0;
        for (int ay = 0; ay < img_a.height; ay += 4) {
            for (int ax = 0; ax < img_a.width; ax += 4) {
                double bw = H_inv[6] * ax + H_inv[7] * ay + H_inv[8];
                if (bw <= 1e-5) continue;
                double bx = (H_inv[0] * ax + H_inv[1] * ay + H_inv[2]) / bw;
                double by = (H_inv[3] * ax + H_inv[4] * ay + H_inv[5]) / bw;
                if (bx >= 0.0 && bx <= img_b.width - 1.0 &&
                    by >= 0.0 && by <= img_b.height - 1.0) {
                    int bxi = static_cast<int>(bx + 0.5);
                    int byi = static_cast<int>(by + 0.5);
                    size_t ia = (static_cast<size_t>(ay) * img_a.width + ax) * 3;
                    size_t ib = (static_cast<size_t>(byi) * img_b.width + bxi) * 3;
                    sum_a[0] += img_a.data[ia + 0];
                    sum_a[1] += img_a.data[ia + 1];
                    sum_a[2] += img_a.data[ia + 2];
                    sum_b[0] += img_b.data[ib + 0];
                    sum_b[1] += img_b.data[ib + 1];
                    sum_b[2] += img_b.data[ib + 2];
                    ++overlap_cnt;
                }
            }
        }
        if (overlap_cnt >= 100) {
            for (int c = 0; c < 3; ++c) {
                if (sum_b[c] > 1.0) {
                    float r = static_cast<float>(sum_a[c] / sum_b[c]);
                    gain[c] = clamp_val(r, 0.80f, 1.25f);
                }
            }
        }
    }

    out_pano.width = out_w;
    out_pano.height = out_h;
    out_pano.data.assign(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3, 0);

    const uint8_t* ptr_a = img_a.data.data();
    const uint8_t* ptr_b = img_b.data.data();
    uint8_t* ptr_out = out_pano.data.data();
    const int wa = img_a.width, ha = img_a.height;
    const int wb = img_b.width, hb = img_b.height;

    for (int cy = 0; cy < out_h; ++cy) {
        const int ay = cy + off_y;
        const bool y_in_a = (ay >= 0 && ay < ha);
        uint8_t* out_row = ptr_out + static_cast<size_t>(cy) * out_w * 3;

        for (int cx = 0; cx < out_w; ++cx) {
            const int ax = cx + off_x;
            const bool in_a = y_in_a && (ax >= 0 && ax < wa);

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

            if (!in_a && !in_b) continue;

            if (in_a && !in_b) {
                size_t ia = (static_cast<size_t>(ay) * wa + ax) * 3;
                out_row[3 * cx + 0] = ptr_a[ia + 0];
                out_row[3 * cx + 1] = ptr_a[ia + 1];
                out_row[3 * cx + 2] = ptr_a[ia + 2];
                continue;
            }

            // Bilinear sample Image B
            int x0 = static_cast<int>(bx);
            int y0 = static_cast<int>(by);
            int x1 = std::min(x0 + 1, wb - 1);
            int y1 = std::min(y0 + 1, hb - 1);
            float fx = static_cast<float>(bx - x0);
            float fy = static_cast<float>(by - y0);

            size_t i00 = (static_cast<size_t>(y0) * wb + x0) * 3;
            size_t i10 = (static_cast<size_t>(y0) * wb + x1) * 3;
            size_t i01 = (static_cast<size_t>(y1) * wb + x0) * 3;
            size_t i11 = (static_cast<size_t>(y1) * wb + x1) * 3;

            float cb[3];
            for (int c = 0; c < 3; ++c) {
                float v0 = ptr_b[i00 + c] + fx * (ptr_b[i10 + c] - ptr_b[i00 + c]);
                float v1 = ptr_b[i01 + c] + fx * (ptr_b[i11 + c] - ptr_b[i01 + c]);
                cb[c] = clamp_val((v0 + fy * (v1 - v0)) * gain[c], 0.0f, 255.0f);
            }

            if (!in_a) {
                out_row[3 * cx + 0] = static_cast<uint8_t>(cb[0] + 0.5f);
                out_row[3 * cx + 1] = static_cast<uint8_t>(cb[1] + 0.5f);
                out_row[3 * cx + 2] = static_cast<uint8_t>(cb[2] + 0.5f);
            } else {
                float w_a = edge_feather_weight(static_cast<float>(ax), static_cast<float>(ay), wa, ha);
                float w_b = edge_feather_weight(static_cast<float>(bx), static_cast<float>(by), wb, hb);
                float inv_sum = 1.0f / (w_a + w_b);
                size_t ia = (static_cast<size_t>(ay) * wa + ax) * 3;
                for (int c = 0; c < 3; ++c) {
                    float ca_val = static_cast<float>(ptr_a[ia + c]);
                    float blended = (w_a * ca_val + w_b * cb[c]) * inv_sum;
                    out_row[3 * cx + 0 + c] = static_cast<uint8_t>(clamp_val(static_cast<int>(blended + 0.5f), 0, 255));
                }
            }
        }
    }
    return true;
}

}  // namespace

void front_v0(const ImageRGB& img, const StitchConfig& cfg,
              FeatureSet& out, StageTimings& t) {
    out.width = img.width;
    out.height = img.height;
    out.kps.clear();
    out.descs.clear();

    // Stage 1: Preprocessing (Grayscale + Gaussian Pyramid)
    auto t1_s = Clock::now();
    std::vector<PyramidLevel> pyr;
    build_pyramid(img, cfg, pyr);
    auto t1_e = Clock::now();
    t.stage1_preproc_ms += elapsed_ms(t1_s, t1_e);

    // Stage 2: Keypoint detection (FAST-9 + Harris + 3x3 NMS + Grid Top-K + Orientation + Canonical Sort)
    auto t2_s = Clock::now();
    detect_keypoints(pyr, cfg, out.kps);
    auto t2_e = Clock::now();
    t.stage2_detect_ms += elapsed_ms(t2_s, t2_e);

    // Stage 3: Description (256-bit Rotated BRIEF)
    auto t3_s = Clock::now();
    int8_t pattern[256][4];
    get_brief_pattern(pattern);
    compute_descriptors(pyr, out.kps, pattern, out.descs);
    auto t3_e = Clock::now();
    t.stage3_describe_ms += elapsed_ms(t3_s, t3_e);
}

void back_v0(const ImageRGB& img_a, const ImageRGB& img_b,
             const FeatureSet& fa, const FeatureSet& fb,
             const StitchConfig& cfg, StitchResult& res) {
    res.kp_a = static_cast<int>(fa.kps.size());
    res.kp_b = static_cast<int>(fb.kps.size());

    // Stage 4: Matching (Brute-Force Hamming + Lowe's Ratio Test)
    auto t4_s = Clock::now();
    std::vector<Match> matches;
    match_descriptors(fa.descs, fb.descs, cfg, matches);
    auto t4_e = Clock::now();
    res.timings.stage4_match_ms = elapsed_ms(t4_s, t4_e);
    res.good_matches = static_cast<int>(matches.size());

    // Stage 5: Homography estimation (RANSAC + Normalized DLT + LM refinement)
    auto t5_s = Clock::now();
    std::vector<float> ax(matches.size()), ay(matches.size());
    std::vector<float> bx(matches.size()), by(matches.size());
    for (size_t i = 0; i < matches.size(); ++i) {
        const Keypoint& ka = fa.kps[matches[i].idx_a];
        const Keypoint& kb = fb.kps[matches[i].idx_b];
        ax[i] = ka.x; ay[i] = ka.y;
        bx[i] = kb.x; by[i] = kb.y;
    }
    float scaled_thresh = cfg.base_ransac_thresh * (static_cast<float>(img_a.width) / 1280.0f);
    double refine_ms = 0.0;
    bool h_ok = estimate_homography_ransac_cpu_impl(
        ax, ay, bx, by, cfg.ransac_iterations, scaled_thresh, cfg.ransac_seed,
        res.H, res.inliers, &refine_ms);
    auto t5_e = Clock::now();
    res.timings.stage5_homography_ms = elapsed_ms(t5_s, t5_e);
    res.timings.stage5_cpu_refine_ms = refine_ms;

    // Stage 6: Warping and blending
    auto t6_s = Clock::now();
    bool warp_ok = false;
    if (h_ok && res.inliers >= 6) {
        warp_ok = warp_and_blend(img_a, img_b, res.H, cfg.enable_gain_comp, res.panorama);
    }
    if (!warp_ok) {
        // Fallback safe canvas so pipeline completes cleanly without OOM
        res.panorama = img_a;
        res.success = false;
        res.message = h_ok ? "Degenerate homography or canvas out of bounds" : "Insufficient inliers for homography";
    } else {
        res.success = true;
        res.message = "OK";
    }
    auto t6_e = Clock::now();
    res.timings.stage6_warp_blend_ms = elapsed_ms(t6_s, t6_e);
}

StitchResult run_v0(const ImageRGB& img_a, const ImageRGB& img_b, const StitchConfig& cfg) {
    StitchResult res;
    auto t_start = Clock::now();

    FeatureSet fa, fb;
    front_v0(img_a, cfg, fa, res.timings);
    front_v0(img_b, cfg, fb, res.timings);
    back_v0(img_a, img_b, fa, fb, cfg, res);

    auto t_end = Clock::now();
    res.timings.h2d_transfer_ms = 0.0;
    res.timings.d2h_transfer_ms = 0.0;
    res.timings.total_kernel_ms = 0.0;
    res.timings.total_compute_ms =
        res.timings.stage1_preproc_ms + res.timings.stage2_detect_ms +
        res.timings.stage3_describe_ms + res.timings.stage4_match_ms +
        res.timings.stage5_homography_ms + res.timings.stage6_warp_blend_ms;
    res.timings.end_to_end_ms = elapsed_ms(t_start, t_end);
    return res;
}

bool save_feature_set(const std::string& path, const FeatureSet& fs) {
    std::ofstream ofs(path.c_str(), std::ios::binary);
    if (!ofs) return false;

    const char magic[4] = {'F', 'E', 'A', 'T'};
    const int32_t n = static_cast<int32_t>(fs.kps.size());
    const int32_t w = static_cast<int32_t>(fs.width);
    const int32_t h = static_cast<int32_t>(fs.height);
    if (static_cast<size_t>(n) != fs.descs.size()) return false;

    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(int32_t));
    ofs.write(reinterpret_cast<const char*>(&w), sizeof(int32_t));
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(int32_t));

    for (int32_t i = 0; i < n; ++i) {
        const Keypoint& kp = fs.kps[static_cast<size_t>(i)];
        float vals[6] = {kp.x, kp.y, kp.lx, kp.ly, kp.score, kp.angle};
        int32_t lvl = static_cast<int32_t>(kp.level);
        ofs.write(reinterpret_cast<const char*>(vals), sizeof(vals));
        ofs.write(reinterpret_cast<const char*>(&lvl), sizeof(int32_t));
    }
    for (int32_t i = 0; i < n; ++i) {
        ofs.write(reinterpret_cast<const char*>(fs.descs[static_cast<size_t>(i)].words),
                  8 * sizeof(uint32_t));
    }
    return ofs.good();
}

bool load_feature_set(const std::string& path, FeatureSet& fs) {
    std::ifstream ifs(path.c_str(), std::ios::binary);
    if (!ifs) return false;

    char magic[4] = {0, 0, 0, 0};
    int32_t n = 0, w = 0, h = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(&w), sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(&h), sizeof(int32_t));
    if (!ifs || std::memcmp(magic, "FEAT", 4) != 0 || n < 0 || w < 0 || h < 0) {
        return false;
    }

    fs.width = static_cast<int>(w);
    fs.height = static_cast<int>(h);
    fs.kps.resize(static_cast<size_t>(n));
    fs.descs.resize(static_cast<size_t>(n));

    for (int32_t i = 0; i < n; ++i) {
        float vals[6] = {0};
        int32_t lvl = 0;
        ifs.read(reinterpret_cast<char*>(vals), sizeof(vals));
        ifs.read(reinterpret_cast<char*>(&lvl), sizeof(int32_t));
        Keypoint& kp = fs.kps[static_cast<size_t>(i)];
        kp.x = vals[0];
        kp.y = vals[1];
        kp.lx = vals[2];
        kp.ly = vals[3];
        kp.score = vals[4];
        kp.angle = vals[5];
        kp.level = static_cast<int>(lvl);
    }
    for (int32_t i = 0; i < n; ++i) {
        ifs.read(reinterpret_cast<char*>(fs.descs[static_cast<size_t>(i)].words),
                 8 * sizeof(uint32_t));
    }
    return ifs.good();
}

