/**
 * @file v0_stage6_warp_blend.cpp
 * @brief V0 Stage 6 (CPU): Canvas bounds check, overlap RGB gain compensation,
 *        inverse bilinear warping, and analytic edge feathering [R3, R12].
 */

#include "v0_internal.h"

#include <algorithm>
#include <cmath>

namespace v0 {
namespace {

inline float edge_feather_weight(float x, float y, int w, int h) {
    const float wx = std::min(x + 1.0f, static_cast<float>(w) - x) / (0.5f * static_cast<float>(w));
    const float wy = std::min(y + 1.0f, static_cast<float>(h) - y) / (0.5f * static_cast<float>(h));
    const float weight = std::min(wx, wy);
    return clamp_val(weight, 1e-4f, 1.0f);
}

}  // namespace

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

    const int off_x = static_cast<int>(std::floor(min_x));
    const int off_y = static_cast<int>(std::floor(min_y));
    const int out_w = static_cast<int>(std::ceil(max_x)) - off_x + 1;
    const int out_h = static_cast<int>(std::ceil(max_y)) - off_y + 1;

    // Guard against runaway canvas allocation on extreme projective failure
    const int max_allowed_w = 3 * (img_a.width + img_b.width);
    const int max_allowed_h = 3 * std::max(img_a.height, img_b.height);
    if (out_w <= 0 || out_h <= 0 || out_w > max_allowed_w || out_h > max_allowed_h) {
        return false;
    }

    // Per-channel overlap gain compensation (sampled every 4 px) [R12]
    float gain[3] = {1.0f, 1.0f, 1.0f};
    if (enable_gain_comp) {
        double sum_a[3] = {0.0, 0.0, 0.0};
        double sum_b[3] = {0.0, 0.0, 0.0};
        int overlap_cnt = 0;
        for (int ay = 0; ay < img_a.height; ay += 4) {
            for (int ax = 0; ax < img_a.width; ax += 4) {
                const double bw = H_inv[6] * ax + H_inv[7] * ay + H_inv[8];
                if (bw <= 1e-5) continue;
                const double bx = (H_inv[0] * ax + H_inv[1] * ay + H_inv[2]) / bw;
                const double by = (H_inv[3] * ax + H_inv[4] * ay + H_inv[5]) / bw;
                if (bx >= 0.0 && bx <= img_b.width - 1.0 &&
                    by >= 0.0 && by <= img_b.height - 1.0) {
                    const int bxi = static_cast<int>(bx + 0.5);
                    const int byi = static_cast<int>(by + 0.5);
                    const size_t ia = (static_cast<size_t>(ay) * img_a.width + ax) * 3;
                    const size_t ib = (static_cast<size_t>(byi) * img_b.width + bxi) * 3;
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
                    const float r = static_cast<float>(sum_a[c] / sum_b[c]);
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

            const double bw = H_inv[6] * ax + H_inv[7] * ay + H_inv[8];
            double bx = 0.0, by = 0.0;
            bool in_b = false;
            if (bw > 1e-5) {
                const double inv_bw = 1.0 / bw;
                bx = (H_inv[0] * ax + H_inv[1] * ay + H_inv[2]) * inv_bw;
                by = (H_inv[3] * ax + H_inv[4] * ay + H_inv[5]) * inv_bw;
                in_b = (bx >= 0.0 && bx <= static_cast<double>(wb - 1) &&
                        by >= 0.0 && by <= static_cast<double>(hb - 1));
            }

            if (!in_a && !in_b) continue;

            if (in_a && !in_b) {
                const size_t ia = (static_cast<size_t>(ay) * wa + ax) * 3;
                out_row[3 * cx + 0] = ptr_a[ia + 0];
                out_row[3 * cx + 1] = ptr_a[ia + 1];
                out_row[3 * cx + 2] = ptr_a[ia + 2];
                continue;
            }

            // Bilinear sample Image B
            const int x0 = static_cast<int>(bx);
            const int y0 = static_cast<int>(by);
            const int x1 = std::min(x0 + 1, wb - 1);
            const int y1 = std::min(y0 + 1, hb - 1);
            const float fx = static_cast<float>(bx - x0);
            const float fy = static_cast<float>(by - y0);

            const size_t i00 = (static_cast<size_t>(y0) * wb + x0) * 3;
            const size_t i10 = (static_cast<size_t>(y0) * wb + x1) * 3;
            const size_t i01 = (static_cast<size_t>(y1) * wb + x0) * 3;
            const size_t i11 = (static_cast<size_t>(y1) * wb + x1) * 3;

            float cb[3];
            for (int c = 0; c < 3; ++c) {
                const float v0 = ptr_b[i00 + c] + fx * (ptr_b[i10 + c] - ptr_b[i00 + c]);
                const float v1 = ptr_b[i01 + c] + fx * (ptr_b[i11 + c] - ptr_b[i01 + c]);
                cb[c] = clamp_val((v0 + fy * (v1 - v0)) * gain[c], 0.0f, 255.0f);
            }

            if (!in_a) {
                out_row[3 * cx + 0] = static_cast<uint8_t>(cb[0] + 0.5f);
                out_row[3 * cx + 1] = static_cast<uint8_t>(cb[1] + 0.5f);
                out_row[3 * cx + 2] = static_cast<uint8_t>(cb[2] + 0.5f);
            } else {
                const float w_a = edge_feather_weight(static_cast<float>(ax), static_cast<float>(ay), wa, ha);
                const float w_b = edge_feather_weight(static_cast<float>(bx), static_cast<float>(by), wb, hb);
                const float inv_sum = 1.0f / (w_a + w_b);
                const size_t ia = (static_cast<size_t>(ay) * wa + ax) * 3;
                for (int c = 0; c < 3; ++c) {
                    const float ca_val = static_cast<float>(ptr_a[ia + c]);
                    const float blended = (w_a * ca_val + w_b * cb[c]) * inv_sum;
                    out_row[3 * cx + c] = static_cast<uint8_t>(clamp_val(static_cast<int>(blended + 0.5f), 0, 255));
                }
            }
        }
    }
    return true;
}

}  // namespace v0
