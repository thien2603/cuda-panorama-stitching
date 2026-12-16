// Group 12 · Stage 1-3 benchmark, V0-V3. Lines below up to the include are taken from experiments/t4_midterm/bench.cu.
#include <cuda_runtime.h>
#include <iostream>
#include <sstream>
#include <cassert>
/**
 * @file common.h
 * @brief Shared data structures, pipeline configuration, ORB sampling pattern,
 *        homography math utilities, and timing result structs for V0 and CUDA V1-V4.
 *
 * Authors: Group 12 — Tran Danh Thien (23127120), Thieu Quang Vinh (23127143)
 * External references:
 *   - Rublee et al., "ORB: an efficient alternative to SIFT or SURF", ICCV 2011.
 *   - Hartley & Zisserman, "Multiple View Geometry in Computer Vision" (Normalized DLT).
 */

#ifndef STITCH_COMMON_H
#define STITCH_COMMON_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

struct ImageRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;  // packed RGB, size = width * height * 3

    bool empty() const { return width <= 0 || height <= 0 || data.empty(); }
    size_t num_pixels() const {
        return static_cast<size_t>(width) * static_cast<size_t>(height);
    }
};

struct Keypoint {
    float x = 0.0f;       // x in base image coordinates
    float y = 0.0f;       // y in base image coordinates
    float lx = 0.0f;      // x in pyramid level coordinates
    float ly = 0.0f;      // y in pyramid level coordinates
    float score = 0.0f;   // Harris corner score
    float angle = 0.0f;   // orientation in radians (intensity centroid)
    int level = 0;        // pyramid octave/level index
};

struct Descriptor256 {
    uint32_t words[8];
};

struct Match {
    int idx_a = -1;
    int idx_b = -1;
    int dist = 256;
};

// Output of Stages 1-3 for ONE image on host (used for V0, dumping, and verification).
// Always sorted canonically by (level asc, score desc, y asc, x asc) per D4.
struct FeatureSet {
    int width = 0;
    int height = 0;
    std::vector<Keypoint>      kps;
    std::vector<Descriptor256> descs;  // descs[i] corresponds to kps[i]

    bool empty() const { return kps.empty(); }
    size_t size() const { return kps.size(); }
};

// Same feature set stored on GPU in Structure-of-Arrays (SoA) layout for coalesced access.
struct DeviceFeatures {
    int n = 0;
    int width = 0;
    int height = 0;
    float*    x     = nullptr;  // base-image x coords
    float*    y     = nullptr;  // base-image y coords
    float*    score = nullptr;  // Harris corner score
    float*    angle = nullptr;  // orientation in radians
    int*      level = nullptr;  // pyramid level index
    uint32_t* desc  = nullptr;  // n * 8 uint32_t words
};

// Canonical deterministic ordering of (kps, descs) shared across V0 and GPU V1..V4 (D4).
inline void sort_feature_set(FeatureSet& fs) {
    const size_t n = fs.kps.size();
    if (n <= 1 || fs.descs.size() != n) return;
    std::vector<size_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
        const Keypoint& ka = fs.kps[a];
        const Keypoint& kb = fs.kps[b];
        if (ka.level != kb.level) return ka.level < kb.level;
        if (ka.score != kb.score) return ka.score > kb.score;
        if (ka.y != kb.y) return ka.y < kb.y;
        return ka.x < kb.x;
    });
    std::vector<Keypoint> sorted_kps(n);
    std::vector<Descriptor256> sorted_descs(n);
    for (size_t i = 0; i < n; ++i) {
        sorted_kps[i] = fs.kps[perm[i]];
        sorted_descs[i] = fs.descs[perm[i]];
    }
    fs.kps.swap(sorted_kps);
    fs.descs.swap(sorted_descs);
}

struct StitchConfig {
    int num_levels = 6;
    float scale_factor = 1.2f;
    int fast_threshold = 14;
    int max_keypoints = 4000;
    int border_margin = 18;
    float harris_k = 0.04f;
    float ratio_threshold = 0.78f;
    int max_hamming_dist = 80;
    int ransac_iterations = 2000;
    float base_ransac_thresh = 4.0f;  // at 1280px width; scaled linearly with W_A
    uint32_t ransac_seed = 42u;
    bool enable_gain_comp = true;
};

struct StageTimings {
    double stage1_preproc_ms = 0.0;
    double stage2_detect_ms = 0.0;
    double stage3_describe_ms = 0.0;
    double stage4_match_ms = 0.0;
    double stage5_homography_ms = 0.0;
    double stage5_cpu_refine_ms = 0.0;  // CPU DLT+LM tail inside Stage 5 (trade-off analysis)
    double stage6_warp_blend_ms = 0.0;
    double h2d_transfer_ms = 0.0;
    double d2h_transfer_ms = 0.0;
    double total_kernel_ms = 0.0;       // GPU kernel-only time (0.0 for V0 CPU)
    double total_compute_ms = 0.0;
    double end_to_end_ms = 0.0;
};

struct StitchResult {
    ImageRGB panorama;
    double H[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // maps Image B -> Image A
    int kp_a = 0;
    int kp_b = 0;
    int good_matches = 0;
    int inliers = 0;
    bool success = false;
    std::string message;
    StageTimings timings;
};

// Deterministic 256-pair rotated BRIEF pattern in [-14, 14] x [-14, 14].
// Identical table used by V0 CPU and CUDA __constant__ memory in V1-V4.
inline void get_brief_pattern(int8_t out_pattern[256][4]) {
    // Deterministic Xorshift32 + Box-Muller-like bounded integer sampling
    // centered inside patch radius 14 (well within border_margin=18).
    uint32_t state = 0x5EED1234u;
    auto next_u32 = [&state]() -> uint32_t {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    auto sample_coord = [&next_u32]() -> int8_t {
        // Sum of 3 centered uniform steps approximates Gaussian inside [-14, 14]
        int s = 0;
        for (int k = 0; k < 3; ++k) {
            int v = static_cast<int>(next_u32() % 11u) - 5;  // [-5, +5]
            s += v;
        }
        if (s < -14) s = -14;
        if (s > 14) s = 14;
        return static_cast<int8_t>(s);
    };
    auto sample_point = [&sample_coord](int8_t& ox, int8_t& oy) {
        do {
            ox = sample_coord();
            oy = sample_coord();
        } while (static_cast<int>(ox) * ox + static_cast<int>(oy) * oy > 196);
    };
    for (int i = 0; i < 256; ++i) {
        int8_t x1, y1, x2, y2;
        sample_point(x1, y1);
        sample_point(x2, y2);
        // Ensure pair points are distinct
        if (x1 == x2 && y1 == y2) {
            x2 = static_cast<int8_t>((x1 >= 0) ? x1 - 3 : x1 + 3);
        }
        out_pattern[i][0] = x1;
        out_pattern[i][1] = y1;
        out_pattern[i][2] = x2;
        out_pattern[i][3] = y2;
    }
}

inline bool invert_3x3(const double H[9], double Hinv[9]) {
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
    if (std::fabs(det) < 1e-14) return false;
    double inv_det = 1.0 / det;
    Hinv[0] = c00 * inv_det; Hinv[1] = c01 * inv_det; Hinv[2] = c02 * inv_det;
    Hinv[3] = c10 * inv_det; Hinv[4] = c11 * inv_det; Hinv[5] = c12 * inv_det;
    Hinv[6] = c20 * inv_det; Hinv[7] = c21 * inv_det; Hinv[8] = c22 * inv_det;
    return true;
}

inline void project_point(const double H[9], double x, double y, double& ox, double& oy, double& ow) {
    ow = H[6] * x + H[7] * y + H[8];
    ox = (H[0] * x + H[1] * y + H[2]) / ow;
    oy = (H[3] * x + H[4] * y + H[5]) / ow;
}

#endif  // STITCH_COMMON_H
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
        int r = p[3 * i + 0];
        int g = p[3 * i + 1];
        int b = p[3 * i + 2];
        gray[i] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
    }
}

void gaussian_blur_7x7_separable(
    const uint8_t* src, uint8_t* dst, int w, int h, std::vector<float>& tmp) {
    // 7-tap Gaussian weights for sigma = 1.6 (normalized sum = 1.0)
    static const float k[7] = {
        0.032946f, 0.097782f, 0.196550f, 0.245444f, 0.196550f, 0.097782f, 0.032946f
    };
    tmp.resize(static_cast<size_t>(w) * static_cast<size_t>(h));

    // Horizontal pass
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = src + y * w;
        float* out_row = tmp.data() + y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int t = -3; t <= 3; ++t) {
                int xx = clamp_val(x + t, 0, w - 1);
                acc += k[t + 3] * static_cast<float>(row[xx]);
            }
            out_row[x] = acc;
        }
    }

    // Vertical pass
    for (int y = 0; y < h; ++y) {
        uint8_t* out_row = dst + y * w;
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            for (int t = -3; t <= 3; ++t) {
                int yy = clamp_val(y + t, 0, h - 1);
                acc += k[t + 3] * tmp[yy * w + x];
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

    uint32_t hi_mask = 0u;
    uint32_t lo_mask = 0u;
    for (int k = 0; k < 16; ++k) {
        int v = img[(y + dy[k]) * w + (x + dx[k])];
        if (v > hi_t) hi_mask |= (1u << k);
        if (v < lo_t) lo_mask |= (1u << k);
    }

    auto has_9_contiguous = [](uint32_t mask16) -> bool {
        uint32_t m = mask16 | (mask16 << 16);
        uint32_t m2 = m & (m >> 1);
        uint32_t m4 = m2 & (m2 >> 2);
        uint32_t m8 = m4 & (m4 >> 4);
        return ((m8 & (m8 >> 1)) & 0xFFFFu) != 0u;
    };
    return has_9_contiguous(hi_mask) || has_9_contiguous(lo_mask);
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
    // Intensity centroid moments over circular patch radius = 15
    float m10 = 0.0f;
    float m01 = 0.0f;
    for (int dy = -15; dy <= 15; ++dy) {
        const uint8_t* row = smooth + (y + dy) * w;
        int max_dx = static_cast<int>(std::sqrt(static_cast<float>(225 - dy * dy)));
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

}

constexpr int ORB_PATCH_RADIUS=15, GAUSSIAN_RADIUS=3;
namespace helper {
__device__ int clamp_i(int x,int a,int b){return min(max(x,a),b);}
__device__ float clamp_f(float x,float a,float b){return fminf(fmaxf(x,a),b);}
__host__ __device__ int div_up(int x,int y){return (x+y-1)/y;}
int next_pow2(int x){int n=1;while(n<x)n*=2;return n;}
struct PyramidMeta { const uint8_t* smooth[8];int w[8];int h[8]; };
inline void compute_level_quotas(const int* w, const int* h, int num_levels,
                                 int max_keypoints, std::vector<int>& out_quotas) {
    out_quotas.assign(static_cast<size_t>(num_levels), 0);
    if (num_levels <= 0) return;

    double total_area = 0.0;
    for (int l = 0; l < num_levels; ++l) {
        total_area += static_cast<double>(w[l]) * h[l];
    }

    int assigned = 0;
    for (int l = 0; l < num_levels; ++l) {
        const double frac = (static_cast<double>(w[l]) * h[l]) / total_area;
        out_quotas[l] = std::max(10, static_cast<int>(std::round(max_keypoints * frac)));
        assigned += out_quotas[l];
    }
    out_quotas[0] += (max_keypoints - assigned);
}

// Deterministic 3x3 NMS check (strict '>' for upper-left neighbors, '>=' for lower-right)
__device__ __forceinline__ bool is_nms3x3_max(
    const float* __restrict__ score_map, int w, int x, int y, float& out_score) {
    const float* rm = score_map + (y - 1) * w;
    const float* r0 = score_map + y * w;
    const float* rp = score_map + (y + 1) * w;

    const float s = r0[x];
    out_score = s;
    if (s <= 0.0f) return false;

    return (s > rm[x - 1] && s > rm[x] && s > rm[x + 1] &&
            s > r0[x - 1] && s >= r0[x + 1] &&
            s >= rp[x - 1] && s >= rp[x] && s >= rp[x + 1]);
}

// Exact integer Intensity Centroid orientation over circular r = ORB_PATCH_RADIUS patch
__device__ __forceinline__ float compute_ic_angle(
    const uint8_t* __restrict__ smooth, int w, int cx, int cy) {
    const int r2 = ORB_PATCH_RADIUS * ORB_PATCH_RADIUS;
    int m10 = 0;
    int m01 = 0;
    for (int dy = -ORB_PATCH_RADIUS; dy <= ORB_PATCH_RADIUS; ++dy) {
        const uint8_t* row = smooth + (cy + dy) * w;
        const int max_dx = static_cast<int>(sqrtf(static_cast<float>(r2 - dy * dy)));
        for (int dx = -max_dx; dx <= max_dx; ++dx) {
            const int val = static_cast<int>(row[cx + dx]);
            m10 += dx * val;
            m01 += dy * val;
        }
    }
    return static_cast<float>(atan2(static_cast<double>(m01), static_cast<double>(m10)));
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool fast9(const uint8_t* p, int w, int threshold) {
    // Caller guarantees a 3-pixel margin. Midterm 3-of-4 heuristic, stricter than general FAST-9.
    
    const int high = *p + threshold, low = *p - threshold;
    const int a = p[-3*w], b = p[3], c = p[3*w], d = p[-3];
    if ((a > high) + (b > high) + (c > high) + (d > high) < 3 &&
        (a < low)  + (b < low)  + (c < low)  + (d < low)  < 3) return false;

    const int dx[] = {0,1,2,3,3,3,2,1,0,-1,-2,-3,-3,-3,-2,-1};
    const int dy[] = {-3,-3,-2,-1,0,1,2,3,3,3,2,1,0,-1,-2,-3};
    unsigned bright = 0, dark = 0;
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int i = 0; i < 16; ++i) {
        const int v = p[dy[i]*w + dx[i]];
        if (v > high) bright |= 1u << i;
        if (v < low) dark |= 1u << i;
    }
    // Duplicate the circle to include arcs crossing sample 15 -> 0.
    // Successive intersections find runs of length 2, 4, 8 and 9.
    bright |= bright << 16;
    dark |= dark << 16;
    bright &= bright >> 1; dark &= dark >> 1;
    bright &= bright >> 2; dark &= dark >> 2;
    bright &= bright >> 4; dark &= dark >> 4;
    return ((bright & (bright >> 1)) | (dark & (dark >> 1))) != 0;
}

}
__global__ void rgb_to_gray_v1(
    const uint8_t* __restrict__ rgb,
    uint8_t* __restrict__ gray,
    int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const int idx = y * w + x;
    const int base = idx * 3;
    int lum=(77*rgb[base]+150*rgb[base+1]+29*rgb[base+2]+128)>>8;
    gray[idx] = static_cast<uint8_t>(helper::clamp_i(lum, 0, 255));
}

__global__ void gaussian_blur_h_v1(
    const uint8_t* __restrict__ src,
    float* __restrict__ tmp,
    const float* __restrict__ k7,
    int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const uint8_t* row = src + y * w;
    float acc = 0.0f;
    for (int t = -GAUSSIAN_RADIUS; t <= GAUSSIAN_RADIUS; ++t) {
        const int xx = helper::clamp_i(x + t, 0, w - 1);
        acc = __fadd_rn(acc, __fmul_rn(k7[t + GAUSSIAN_RADIUS], static_cast<float>(row[xx])));
    }
    tmp[y * w + x] = acc;
}

__global__ void gaussian_blur_v_v1(
    const float* __restrict__ tmp,
    uint8_t* __restrict__ dst,
    const float* __restrict__ k7,
    int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float acc = 0.0f;
    for (int t = -GAUSSIAN_RADIUS; t <= GAUSSIAN_RADIUS; ++t) {
        const int yy = helper::clamp_i(y + t, 0, h - 1);
        acc = __fadd_rn(acc, __fmul_rn(k7[t + GAUSSIAN_RADIUS], tmp[yy * w + x]));
    }
    const int iv = static_cast<int>(__fadd_rn(acc, 0.5f));
    dst[y * w + x] = static_cast<uint8_t>(helper::clamp_i(iv, 0, 255));
}

__global__ void downsample_bilinear_v1(
    const uint8_t* __restrict__ src, int sw, int sh,
    uint8_t* __restrict__ dst, int dw, int dh) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;

    const float rx = static_cast<float>(sw) / static_cast<float>(dw);
    const float ry = static_cast<float>(sh) / static_cast<float>(dh);

    float sx = __fsub_rn(__fmul_rn(__fadd_rn(static_cast<float>(x), 0.5f), rx), 0.5f);
    float sy = __fsub_rn(__fmul_rn(__fadd_rn(static_cast<float>(y), 0.5f), ry), 0.5f);
    sx = helper::clamp_f(sx, 0.0f, static_cast<float>(sw - 1));
    sy = helper::clamp_f(sy, 0.0f, static_cast<float>(sh - 1));

    const int x0 = static_cast<int>(sx);
    const int y0 = static_cast<int>(sy);
    const int x1 = (x0 + 1 < sw) ? (x0 + 1) : (sw - 1);
    const int y1 = (y0 + 1 < sh) ? (y0 + 1) : (sh - 1);
    const float fx = __fsub_rn(sx, static_cast<float>(x0));
    const float fy = __fsub_rn(sy, static_cast<float>(y0));

    const uint8_t* r0 = src + y0 * sw;
    const uint8_t* r1 = src + y1 * sw;
    const float v00 = static_cast<float>(r0[x0]);
    const float v10 = static_cast<float>(r0[x1]);
    const float v01 = static_cast<float>(r1[x0]);
    const float v11 = static_cast<float>(r1[x1]);

    const float v0 = __fadd_rn(v00, __fmul_rn(fx, __fsub_rn(v10, v00)));
    const float v1 = __fadd_rn(v01, __fmul_rn(fx, __fsub_rn(v11, v01)));
    const int iv = static_cast<int>(__fadd_rn(__fadd_rn(v0, __fmul_rn(fy, __fsub_rn(v1, v0))), 0.5f));
    dst[y * dw + x] = static_cast<uint8_t>(helper::clamp_i(iv, 0, 255));
}

__device__ inline float harris_score_5x5_dev(const uint8_t* img, int w, int x, int y, float harris_k) {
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

__global__ void harris_response_v1(
    const uint8_t* __restrict__ raw,
    float* __restrict__ score_map,
    int w, int h, int border, int fast_threshold, float harris_k) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float score = 0.0f;
    if (x >= border && x < w - border && y >= border && y < h - border &&
        (fast_threshold < 0 || helper::fast9(raw + y * w + x, w, fast_threshold))) {
        const float r = harris_score_5x5_dev(raw, w, x, y, harris_k);
        if (r > 0.0f) score = r;
    }
    score_map[y * w + x] = score;
}

static constexpr int GRID_X = 8;
static constexpr int GRID_Y = 5;
static constexpr int NUM_CELLS = GRID_X * GRID_Y;

// Metadata per pyramid level for GPU-side 8x5 cell bucketing & Top-K selection
struct LevelSpecV3 {
    int w;
    int h;
    int quota;
    int key_offset;
    int cell_cap;
    float scale;
    const uint8_t* raw;
    const uint8_t* smooth;
};

__global__ void nms_bin_cells_v3(
    const float* __restrict__ score_map,
    int w, int h, int border,
    uint64_t* __restrict__ cell_keys,
    int* __restrict__ cell_sizes,
    int cell_cap) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x + border;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + border;
    if (x >= w - border || y >= h - border) return;

    float s = 0.0f;
    if (!helper::is_nms3x3_max(score_map, w, x, y, s)) return;

    const int avail_w = w - 2 * border;
    const int avail_h = h - 2 * border;
    int gx = ((x - border) * GRID_X) / avail_w;
    int gy = ((y - border) * GRID_Y) / avail_h;
    if (gx >= GRID_X) gx = GRID_X - 1;
    if (gy >= GRID_Y) gy = GRID_Y - 1;
    const int cell = gy * GRID_X + gx;

    const int slot = atomicAdd(&cell_sizes[cell], 1);
    if (slot < cell_cap) {
        const uint32_t pos = static_cast<uint32_t>(y * w + x);
        const uint64_t key = (static_cast<uint64_t>(~__float_as_uint(s)) << 32) |
                             static_cast<uint64_t>(pos);
        cell_keys[static_cast<size_t>(cell) * cell_cap + slot] = key;
    }
}

// Textbook Batcher (1968) Bitonic Sort over a single block
__device__ void bitonic_sort_block(uint64_t* keys, int n) {
    if (n <= 1) return;
    int length = 1;
    while (length < n) length <<= 1;

    for (int i = n + threadIdx.x; i < length; i += blockDim.x) {
        keys[i] = ~static_cast<uint64_t>(0);
    }
    __syncthreads();

    for (int size = 2; size <= length; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < (length >> 1); i += blockDim.x) {
                const int a = 2 * i - (i & (stride - 1));
                const int b = a + stride;
                const uint64_t left = keys[a];
                const uint64_t right = keys[b];
                if ((left > right) == ((a & size) == 0)) {
                    keys[a] = right;
                    keys[b] = left;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void compute_level_offsets_v3(
    const LevelSpecV3* __restrict__ levels,
    int num_levels,
    int* __restrict__ cell_sizes,
    int* __restrict__ out_offsets) {
    int total = 0;
    out_offsets[0] = 0;
    for (int l = 0; l < num_levels; ++l) {
        const int cap = levels[l].cell_cap;
        int lvl_cnt = 0;
        for (int c = 0; c < NUM_CELLS; ++c) {
            int sz = cell_sizes[l * NUM_CELLS + c];
            if (sz > cap) {
                sz = cap;
                cell_sizes[l * NUM_CELLS + c] = cap;
            }
            lvl_cnt += sz;
        }
        const int kept = (lvl_cnt < levels[l].quota) ? lvl_cnt : levels[l].quota;
        total += kept;
        out_offsets[l + 1] = total;
    }
}

__global__ void bitonic_sort_cells_v3(
    const LevelSpecV3* __restrict__ levels,
    uint64_t* __restrict__ cell_keys,
    const int* __restrict__ cell_sizes) {
    const int gcell = blockIdx.x;
    const int l = gcell / NUM_CELLS;
    const int c = gcell % NUM_CELLS;
    const LevelSpecV3 lvl = levels[l];
    const int n = cell_sizes[gcell];
    if (n <= 1) return;
    bitonic_sort_block(
        cell_keys + static_cast<size_t>(lvl.key_offset) + static_cast<size_t>(c) * lvl.cell_cap,
        n);
}

__device__ __forceinline__ int count_before_sorted(
    const uint64_t* __restrict__ row, int begin, int end, uint64_t key) {
    int lo = begin;
    int hi = end;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (row[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo - begin;
}

// Parallel 40-way binary-search rank merge:
// Pass 0 ranks primary per-cell quotas; Pass 1 ranks overflow refill elements.
__global__ void parallel_rank_merge_v3(
    const LevelSpecV3* __restrict__ levels,
    const uint64_t* __restrict__ cell_keys,
    const int* __restrict__ cell_sizes,
    const int* __restrict__ level_offsets,
    uint64_t* __restrict__ selected) {
    const int l = blockIdx.x / NUM_CELLS;
    const int cell = blockIdx.x % NUM_CELLS;
    const LevelSpecV3 lvl = levels[l];
    const int limit = level_offsets[l + 1] - level_offsets[l];
    if (limit <= 0) return;

    const int per_cell = max(1, helper::div_up(lvl.quota, NUM_CELLS));
    const int* sizes = cell_sizes + l * NUM_CELLS;
    const uint64_t* lists = cell_keys + static_cast<size_t>(lvl.key_offset);

    __shared__ int s_ends[NUM_CELLS];
    __shared__ int s_first_count;

    if (threadIdx.x < NUM_CELLS) {
        s_ends[threadIdx.x] = min(sizes[threadIdx.x], per_cell);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int sum = 0;
        for (int c = 0; c < NUM_CELLS; ++c) sum += s_ends[c];
        s_first_count = sum;
    }
    __syncthreads();

    const int first_count = s_first_count;
    const int refill = max(0, limit - first_count);
    const int my_end = s_ends[cell];
    const int my_n = min(sizes[cell], my_end + refill);

    for (int i = threadIdx.x; i < my_n; i += blockDim.x) {
        const uint64_t key = lists[static_cast<size_t>(cell) * lvl.cell_cap + i];
        const bool is_overflow = (i >= my_end);
        int rank = is_overflow ? first_count : 0;
        for (int c = 0; c < NUM_CELLS && rank < limit; ++c) {
            const int begin = is_overflow ? s_ends[c] : 0;
            const int end = is_overflow ? min(sizes[c], begin + refill) : s_ends[c];
            rank += count_before_sorted(lists + static_cast<size_t>(c) * lvl.cell_cap, begin, end, key);
        }
        if (rank < limit) {
            selected[level_offsets[l] + rank] = key;
        }
    }
}

// Canonical per-level sort in shared memory -> exact (level asc, score desc, y asc, x asc)
__global__ void canonicalize_level_v3(
    uint64_t* __restrict__ selected,
    const int* __restrict__ level_offsets) {
    extern __shared__ uint64_t s_keys[];
    const int start = level_offsets[blockIdx.x];
    const int n = level_offsets[blockIdx.x + 1] - start;
    if (n <= 1) return;

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        s_keys[i] = selected[start + i];
    }
    bitonic_sort_block(s_keys, n);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        selected[start + i] = s_keys[i];
    }
}

// Exact integer Intensity Centroid orientation + SoA feature scatter
__global__ void ic_orientation_scatter_v3(
    const LevelSpecV3* __restrict__ levels,
    const uint64_t* __restrict__ selected,
    const int* __restrict__ level_offsets,
    DeviceFeatures out,
    float* __restrict__ out_lx,
    float* __restrict__ out_ly) {
    const int l = blockIdx.y;
    const int start = level_offsets[l];
    const int end = level_offsets[l + 1];
    const int i = start + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= end) return;

    const LevelSpecV3 lvl = levels[l];
    const uint64_t key = selected[i];
    const uint32_t pos = static_cast<uint32_t>(key & 0xffffffffull);
    const int x = static_cast<int>(pos % static_cast<uint32_t>(lvl.w));
    const int y = static_cast<int>(pos / static_cast<uint32_t>(lvl.w));

    out_lx[i] = static_cast<float>(x);
    out_ly[i] = static_cast<float>(y);
    out.x[i] = static_cast<float>(x) * lvl.scale;
    out.y[i] = static_cast<float>(y) * lvl.scale;
    out.score[i] = __uint_as_float(~static_cast<uint32_t>(key >> 32));
    out.level[i] = l;
    out.angle[i] = helper::compute_ic_angle(lvl.smooth, lvl.w, x, y);
}

void build_level_specs(const int* w, const int* h, const float* scale,
                       uint8_t* const* d_raw, uint8_t* const* d_smooth,
                       int num_levels, const StitchConfig& cfg,
                       std::vector<LevelSpecV3>& out_specs,
                       size_t& out_total_key_slots) {
    out_specs.resize(static_cast<size_t>(num_levels));
    std::vector<int> quotas;
    helper::compute_level_quotas(w, h, num_levels, cfg.max_keypoints, quotas);

    size_t key_off = 0;
    for (int l = 0; l < num_levels; ++l) {
        LevelSpecV3& sp = out_specs[l];
        sp.w = w[l];
        sp.h = h[l];
        sp.scale = scale[l];
        sp.raw = d_raw[l];
        sp.smooth = d_smooth[l];
        sp.quota = quotas[l];

        // 3x3 NMS keeps at most 1 survivor per 2x2 block inside each 8x5 cell
        const int max_per_cell = helper::div_up(w[l], 16) * helper::div_up(h[l], 10);
        sp.cell_cap = std::max(64, helper::next_pow2(max_per_cell));
        sp.key_offset = static_cast<int>(key_off);
        key_off += static_cast<size_t>(NUM_CELLS) * static_cast<size_t>(sp.cell_cap);
    }
    out_total_key_slots = key_off;
}

__global__ void rbrief_describe_v1(
    helper::PyramidMeta pyr,
    const float* __restrict__ kp_lx,
    const float* __restrict__ kp_ly,
    const float* __restrict__ kp_angle,
    const int* __restrict__ kp_level,
    const int8_t* __restrict__ pattern,
    uint32_t* __restrict__ out_desc,
    int n_kps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_kps) return;

    const int lvl = kp_level[i];
    const uint8_t* img = pyr.smooth[lvl];
    const int w = pyr.w[lvl];
    const int h = pyr.h[lvl];

    const float cx = kp_lx[i];
    const float cy = kp_ly[i];
    const float ang = kp_angle[i];
    const float ca = static_cast<float>(cos(static_cast<double>(ang)));
    const float sa = static_cast<float>(sin(static_cast<double>(ang)));

    uint32_t* dst = out_desc + static_cast<size_t>(i) * 8u;
    for (int word = 0; word < 8; ++word) {
        uint32_t bits = 0u;
        const int base = word * 32;
        for (int bit = 0; bit < 32; ++bit) {
            const int p_off = (base + bit) * 4;
            const float p0 = static_cast<float>(pattern[p_off + 0]);
            const float p1 = static_cast<float>(pattern[p_off + 1]);
            const float p2 = static_cast<float>(pattern[p_off + 2]);
            const float p3 = static_cast<float>(pattern[p_off + 3]);

            int rx1 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p0)), __fmul_rn(sa, p1))));
            int ry1 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p0)), __fmul_rn(ca, p1))));
            int rx2 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p2)), __fmul_rn(sa, p3))));
            int ry2 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p2)), __fmul_rn(ca, p3))));

            rx1 = helper::clamp_i(rx1, 0, w - 1);
            ry1 = helper::clamp_i(ry1, 0, h - 1);
            rx2 = helper::clamp_i(rx2, 0, w - 1);
            ry2 = helper::clamp_i(ry2, 0, h - 1);

            const uint8_t v1 = img[ry1 * w + rx1];
            const uint8_t v2 = img[ry2 * w + rx2];
            if (v1 < v2) {
                bits |= (1u << bit);
            }
        }
        dst[word] = bits;
    }
}


__constant__ int8_t cpat[1024];
__constant__ float ck[7];
__global__ void rbrief_const(
    helper::PyramidMeta pyr,
    const float* __restrict__ kp_lx,
    const float* __restrict__ kp_ly,
    const float* __restrict__ kp_angle,
    const int* __restrict__ kp_level,
    const int8_t* __restrict__ pattern,
    uint32_t* __restrict__ out_desc,
    int n_kps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_kps) return;

    const int lvl = kp_level[i];
    const uint8_t* img = pyr.smooth[lvl];
    const int w = pyr.w[lvl];
    const int h = pyr.h[lvl];

    const float cx = kp_lx[i];
    const float cy = kp_ly[i];
    const float ang = kp_angle[i];
    const float ca = static_cast<float>(cos(static_cast<double>(ang)));
    const float sa = static_cast<float>(sin(static_cast<double>(ang)));

    uint32_t* dst = out_desc + static_cast<size_t>(i) * 8u;
    for (int word = 0; word < 8; ++word) {
        uint32_t bits = 0u;
        const int base = word * 32;
        for (int bit = 0; bit < 32; ++bit) {
            const int p_off = (base + bit) * 4;
            const float p0 = static_cast<float>(cpat[p_off + 0]);
            const float p1 = static_cast<float>(cpat[p_off + 1]);
            const float p2 = static_cast<float>(cpat[p_off + 2]);
            const float p3 = static_cast<float>(cpat[p_off + 3]);

            int rx1 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p0)), __fmul_rn(sa, p1))));
            int ry1 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p0)), __fmul_rn(ca, p1))));
            int rx2 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p2)), __fmul_rn(sa, p3))));
            int ry2 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p2)), __fmul_rn(ca, p3))));

            rx1 = helper::clamp_i(rx1, 0, w - 1);
            ry1 = helper::clamp_i(ry1, 0, h - 1);
            rx2 = helper::clamp_i(rx2, 0, w - 1);
            ry2 = helper::clamp_i(ry2, 0, h - 1);

            const uint8_t v1 = img[ry1 * w + rx1];
            const uint8_t v2 = img[ry2 * w + rx2];
            if (v1 < v2) {
                bits |= (1u << bit);
            }
        }
        dst[word] = bits;
    }
}

__global__ void gaussian_blur_h_const(
    const uint8_t* __restrict__ src,
    float* __restrict__ tmp,
    const float* __restrict__ k7,
    int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const uint8_t* row = src + y * w;
    float acc = 0.0f;
    for (int t = -GAUSSIAN_RADIUS; t <= GAUSSIAN_RADIUS; ++t) {
        const int xx = helper::clamp_i(x + t, 0, w - 1);
        acc = __fadd_rn(acc, __fmul_rn(ck[t + GAUSSIAN_RADIUS], static_cast<float>(row[xx])));
    }
    tmp[y * w + x] = acc;
}

__global__ void gaussian_blur_v_const(
    const float* __restrict__ tmp,
    uint8_t* __restrict__ dst,
    const float* __restrict__ k7,
    int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float acc = 0.0f;
    for (int t = -GAUSSIAN_RADIUS; t <= GAUSSIAN_RADIUS; ++t) {
        const int yy = helper::clamp_i(y + t, 0, h - 1);
        acc = __fadd_rn(acc, __fmul_rn(ck[t + GAUSSIAN_RADIUS], tmp[yy * w + x]));
    }
    const int iv = static_cast<int>(__fadd_rn(acc, 0.5f));
    dst[y * w + x] = static_cast<uint8_t>(helper::clamp_i(iv, 0, 255));
}

#include "s123_versions.inc"
