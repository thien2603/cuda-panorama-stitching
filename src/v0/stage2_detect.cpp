/**
 * @file v0/stage2_detect.cpp
 * @brief V0 Stage 2 (CPU): optional FAST-9 gate + 5x5 Harris corner response (Harris & Stephens, 1988),
 *        3x3 NMS, 8x5 grid-stratified Top-K, and Intensity Centroid orientation
 *        (Rublee et al., 2011).
 */

#include "helper/fast9.h"
#include "internal.h"

#include <algorithm>
#include <cmath>

namespace v0 {
namespace {

inline float harris_score_5x5(const uint8_t* img, int w, int x, int y, float harris_k) {
    // 5x5 structure tensor Harris response R = det(M) - k * tr(M)^2 (Harris & Stephens, 1988).
    // Factoring 0.5 out of central differences gives exact integer sums and 0.5^4 = 0.0625.
    int sxx = 0, syy = 0, sxy = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        const uint8_t* r_prev = img + (y + dy - 1) * w;
        const uint8_t* r_curr = img + (y + dy) * w;
        const uint8_t* r_next = img + (y + dy + 1) * w;
        for (int dx = -2; dx <= 2; ++dx) {
            const int xx = x + dx;
            const int dix = static_cast<int>(r_curr[xx + 1]) - static_cast<int>(r_curr[xx - 1]);
            const int diy = static_cast<int>(r_next[xx]) - static_cast<int>(r_prev[xx]);
            sxx += dix * dix;
            syy += diy * diy;
            sxy += dix * diy;
        }
    }
    const int64_t det_i = static_cast<int64_t>(sxx) * syy - static_cast<int64_t>(sxy) * sxy;
    const int64_t tr_i  = static_cast<int64_t>(sxx) + syy;
    const double det_d  = static_cast<double>(det_i);
    const double tr2_d  = static_cast<double>(tr_i * tr_i);
    return static_cast<float>(0.0625 * (det_d - static_cast<double>(harris_k) * tr2_d));
}

inline float compute_ic_angle(const uint8_t* smooth, int w, int x, int y) {
    // Intensity centroid moments over circular ORB patch (radius = 15 -> 31x31) (Rublee et al., 2011)
    const int r2 = ORB_PATCH_RADIUS * ORB_PATCH_RADIUS;
    int m10 = 0;
    int m01 = 0;
    for (int dy = -ORB_PATCH_RADIUS; dy <= ORB_PATCH_RADIUS; ++dy) {
        const uint8_t* row = smooth + (y + dy) * w;
        const int max_dx = static_cast<int>(std::sqrt(static_cast<float>(r2 - dy * dy)));
        for (int dx = -max_dx; dx <= max_dx; ++dx) {
            const int val = static_cast<int>(row[x + dx]);
            m10 += dx * val;
            m01 += dy * val;
        }
    }
    return static_cast<float>(std::atan2(static_cast<double>(m01), static_cast<double>(m10)));
}

}  // namespace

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
        const double frac = (static_cast<double>(pyr[l].w) * pyr[l].h) / total_area;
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

    auto by_score_desc = [](const Keypoint& a, const Keypoint& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.ly != b.ly) return a.ly < b.ly;
        return a.lx < b.lx;
    };

    for (int l = 0; l < L; ++l) {
        const int w = pyr[l].w;
        const int h = pyr[l].h;
        if (w <= 2 * border + 4 || h <= 2 * border + 4) continue;

        score_map.assign(static_cast<size_t>(w) * static_cast<size_t>(h), 0.0f);
        const uint8_t* raw = pyr[l].raw.data();

        // Pass 1: optional FAST-9 gate + 5x5 Harris corner response R = det(M) - k * tr(M)^2
        for (int y = border; y < h - border; ++y) {
            for (int x = border; x < w - border; ++x) {
                if (cfg.fast_threshold >= 0 &&
                    !helper::fast9(raw + y * w + x, w, cfg.fast_threshold)) continue;
                const float r = harris_score_5x5(raw, w, x, y, cfg.harris_k);
                if (r > 0.0f) {
                    score_map[y * w + x] = r;
                }
            }
        }

        // Pass 2: 3x3 Non-Maximum Suppression + 8x5 Spatial Bucketing
        for (int c = 0; c < num_cells; ++c) cells[c].clear();
        const int avail_w = w - 2 * border;
        const int avail_h = h - 2 * border;

        for (int y = border; y < h - border; ++y) {
            const float* rm = score_map.data() + (y - 1) * w;
            const float* r0 = score_map.data() + y * w;
            const float* rp = score_map.data() + (y + 1) * w;
            for (int x = border; x < w - border; ++x) {
                const float s = r0[x];
                if (s <= 0.0f) continue;
                if (s > rm[x - 1] && s > rm[x] && s > rm[x + 1] &&
                    s > r0[x - 1] && s >= r0[x + 1] &&
                    s >= rp[x - 1] && s >= rp[x] && s >= rp[x + 1]) {
                    const int gx = std::min(grid_x - 1, ((x - border) * grid_x) / avail_w);
                    const int gy = std::min(grid_y - 1, ((y - border) * grid_y) / avail_h);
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
        const int quota = level_quota[l];
        const int per_cell = std::max(1, (quota + num_cells - 1) / num_cells);
        std::vector<Keypoint> level_kept;
        std::vector<Keypoint> overflow;
        level_kept.reserve(static_cast<size_t>(quota));

        for (int c = 0; c < num_cells; ++c) {
            auto& bucket = cells[c];
            if (bucket.empty()) continue;
            std::sort(bucket.begin(), bucket.end(), by_score_desc);
            const int take = std::min(per_cell, static_cast<int>(bucket.size()));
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
            const int need = quota - static_cast<int>(level_kept.size());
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

    // Canonical deterministic ordering across CPU and GPU versions (D4)
    std::sort(out_kps.begin(), out_kps.end(), [](const Keypoint& a, const Keypoint& b) {
        if (a.level != b.level) return a.level < b.level;
        if (a.score != b.score) return a.score > b.score;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
}

}  // namespace v0
