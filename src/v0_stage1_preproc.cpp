/**
 * @file v0_stage1_preproc.cpp
 * @brief V0 Stage 1 (CPU): ITU-R BT.601 grayscale [R1], separable 7x7 Gaussian blur [R3],
 *        and multi-scale bilinear image pyramid [R2, R3, R8].
 */

#include "v0_internal.h"

#include <algorithm>
#include <cmath>

namespace v0 {
namespace {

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
    // 1D normalized Gaussian kernel computed directly from G(t) = exp(-t^2 / (2*sigma^2)) [R3]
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
                const int xx = clamp_val(x + t, 0, w - 1);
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
                const int yy = clamp_val(y + t, 0, h - 1);
                acc += k[t + GAUSSIAN_RADIUS] * tmp[yy * w + x];
            }
            const int iv = static_cast<int>(acc + 0.5f);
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
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(y0 + 1, sh - 1);
        const float fy = sy - static_cast<float>(y0);

        const uint8_t* r0 = src + y0 * sw;
        const uint8_t* r1 = src + y1 * sw;
        uint8_t* out = dst + y * dw;
        for (int x = 0; x < dw; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * rx - 0.5f;
            sx = clamp_val(sx, 0.0f, static_cast<float>(sw - 1));
            const int x0 = static_cast<int>(sx);
            const int x1 = std::min(x0 + 1, sw - 1);
            const float fx = sx - static_cast<float>(x0);

            const float v00 = static_cast<float>(r0[x0]);
            const float v10 = static_cast<float>(r0[x1]);
            const float v01 = static_cast<float>(r1[x0]);
            const float v11 = static_cast<float>(r1[x1]);
            const float v0 = v00 + fx * (v10 - v00);
            const float v1 = v01 + fx * (v11 - v01);
            const int iv = static_cast<int>(v0 + fy * (v1 - v0) + 0.5f);
            out[x] = static_cast<uint8_t>(clamp_val(iv, 0, 255));
        }
    }
}

}  // namespace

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
        const int lw = std::max(64, static_cast<int>(std::round(img.width * inv_scale)));
        const int lh = std::max(48, static_cast<int>(std::round(img.height * inv_scale)));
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

}  // namespace v0
