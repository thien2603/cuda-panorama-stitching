/**
 * @file vfront/midterm_cpu.h
 * @brief Stage 1-3 of the midterm V0 (sequential C++), shared by V0 (src/v0/pipeline.cpp)
 *        and by the CUDA front-ends (src/vfront/front.cu) as their bit-exact reference.
 *        Gray BT.601 (integer) -> 6-level pyramid (x1.2) with separable 7-tap Gaussian ->
 *        FAST-9 (3-of-4 quick test, t=14) + Harris 5x5 (k=0.04) -> 3x3 NMS -> 8x5 grid Top-K
 *        (4000 kp) -> intensity-centroid angle (r=15) -> rotated BRIEF 256 bit.
 */
#ifndef STITCH_VFRONT_MIDTERM_CPU_H
#define STITCH_VFRONT_MIDTERM_CPU_H

#include "common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace s123 {

// Midterm parameters are fixed for every front-end version (V0-V4) so timings are comparable.
inline StitchConfig midterm_config(const StitchConfig& in) {
    StitchConfig c = in;
    c.num_levels = 6;
    c.scale_factor = 1.2f;
    c.fast_threshold = 14;
    c.max_keypoints = 4000;
    c.border_margin = 18;
    c.harris_k = 0.04f;
    return c;
}

// Midterm rotated-BRIEF sampling pattern (Xorshift32, seed 0x5EED1234).
inline void get_brief_pattern_midterm(int8_t out_pattern[256][4]) {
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

}  // namespace s123

#endif  // STITCH_VFRONT_MIDTERM_CPU_H
