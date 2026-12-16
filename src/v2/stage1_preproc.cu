/**
 * @file v2/stage1_preproc.cu
 * @brief V2 Stage 1: Separable 7-tap Gaussian blur reading weights from __constant__ memory.
 */

#include "internal.cuh"

namespace v2 {

static __constant__ float ck[7];

__global__ void gaussian_blur_h_const(
    const uint8_t* __restrict__ src,
    float* __restrict__ tmp,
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

void launch_stage1(helper::FrontWork& W, const StitchConfig& cfg, helper::PhaseEvents& ev) {
    static bool ck_ready = false;
    if (!ck_ready) {
        CUDA_CHECK(cudaMemcpyToSymbol(ck, GAUSSIAN_K7, sizeof(GAUSSIAN_K7)));
        ck_ready = true;
    }

    const int bx = cfg.front_bx, by = cfg.front_by;
    const dim3 block(bx, by);
    for (int l = 0; l < W.num_levels; ++l) {
        const int w = W.w[l], h = W.h[l];
        const dim3 grid(helper::div_up(w, bx), helper::div_up(h, by));
        v1::launch_stage1_gray_or_down(W, l, cfg, ev);
        gaussian_blur_h_const<<<grid, block>>>(W.raw[l], W.tmp, w, h);
        ev.mark(helper::PH_BLUR_H);
        gaussian_blur_v_const<<<grid, block>>>(W.tmp, W.smooth[l], w, h);
        ev.mark(helper::PH_BLUR_V);
    }
}

}  // namespace v2
