/**
 * @file v1/stage1_preproc.cu
 * @brief V1 Stage 1 (Basic CUDA): Integer BT.601 grayscale, bilinear downsample,
 *        and separable 7-tap Gaussian blur reading weights from global memory.
 */

#include "internal.cuh"

namespace v1 {

__global__ void rgb_to_gray_v1(
    const uint8_t* __restrict__ rgb,
    uint8_t* __restrict__ gray,
    int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const int idx = y * w + x;
    const int base = idx * 3;
    const int lum = (77 * rgb[base] + 150 * rgb[base + 1] + 29 * rgb[base + 2] + 128) >> 8;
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

void launch_stage1_gray_or_down(helper::FrontWork& W, int l,
                                const StitchConfig& cfg, helper::PhaseEvents& ev) {
    const int w = W.w[l], h = W.h[l];
    const int bx = cfg.front_bx, by = cfg.front_by;
    const dim3 block(bx, by);
    const dim3 grid(helper::div_up(w, bx), helper::div_up(h, by));
    if (l == 0) {
        rgb_to_gray_v1<<<grid, block>>>(W.rgb, W.raw[0], w, h);
    } else {
        downsample_bilinear_v1<<<grid, block>>>(
            W.smooth[l - 1], W.w[l - 1], W.h[l - 1], W.raw[l], w, h);
    }
    ev.mark(l == 0 ? helper::PH_GRAY : helper::PH_DOWN);
}

void launch_stage1(helper::FrontWork& W, const StitchConfig& cfg, helper::PhaseEvents& ev) {
    const int bx = cfg.front_bx, by = cfg.front_by;
    const dim3 block(bx, by);
    for (int l = 0; l < W.num_levels; ++l) {
        const int w = W.w[l], h = W.h[l];
        const dim3 grid(helper::div_up(w, bx), helper::div_up(h, by));
        launch_stage1_gray_or_down(W, l, cfg, ev);
        gaussian_blur_h_v1<<<grid, block>>>(W.raw[l], W.tmp, W.weights, w, h);
        ev.mark(helper::PH_BLUR_H);
        gaussian_blur_v_v1<<<grid, block>>>(W.tmp, W.smooth[l], W.weights, w, h);
        ev.mark(helper::PH_BLUR_V);
    }
}

}  // namespace v1
