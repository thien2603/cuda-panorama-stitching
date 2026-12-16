/**
 * @file v2/stage3_describe.cu
 * @brief V2 Stage 3: Warp-per-keypoint rotated BRIEF (__ballot_sync) reading keypoint count on GPU.
 */

#include "internal.cuh"

namespace v2 {

static constexpr unsigned FULL_MASK = 0xffffffffu;
static constexpr int WARP_BLOCK = 128;

__global__ void rbrief_warp_v2(
    helper::PyramidMeta pyr,
    const float* __restrict__ kp_lx,
    const float* __restrict__ kp_ly,
    const float* __restrict__ kp_angle,
    const int* __restrict__ kp_level,
    const int8_t* __restrict__ pattern,
    uint32_t* __restrict__ out_desc,
    const int* __restrict__ d_n) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (i >= *d_n) return;

    int8_t pr[8][4];
#pragma unroll
    for (int wd = 0; wd < 8; ++wd)
#pragma unroll
        for (int k = 0; k < 4; ++k) pr[wd][k] = pattern[(wd * 32 + lane) * 4 + k];

    const int lvl = kp_level[i];
    const uint8_t* img = pyr.smooth[lvl];
    const int w = pyr.w[lvl], h = pyr.h[lvl];
    const float cx = kp_lx[i], cy = kp_ly[i], ang = kp_angle[i];
    const float ca = static_cast<float>(cos(static_cast<double>(ang)));
    const float sa = static_cast<float>(sin(static_cast<double>(ang)));

    uint32_t mine = 0u;
#pragma unroll
    for (int wd = 0; wd < 8; ++wd) {
        const float p0 = pr[wd][0], p1 = pr[wd][1], p2 = pr[wd][2], p3 = pr[wd][3];
        int rx1 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p0)), __fmul_rn(sa, p1))));
        int ry1 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p0)), __fmul_rn(ca, p1))));
        int rx2 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p2)), __fmul_rn(sa, p3))));
        int ry2 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p2)), __fmul_rn(ca, p3))));
        rx1 = helper::clamp_i(rx1, 0, w - 1);
        ry1 = helper::clamp_i(ry1, 0, h - 1);
        rx2 = helper::clamp_i(rx2, 0, w - 1);
        ry2 = helper::clamp_i(ry2, 0, h - 1);
        const bool bit = img[ry1 * w + rx1] < img[ry2 * w + rx2];
        const uint32_t word = __ballot_sync(FULL_MASK, bit);
        if (lane == wd) mine = word;
    }
    if (lane < 8) {
        out_desc[static_cast<size_t>(i) * 8u + lane] = mine;
    }
}

void launch_stage3(helper::FrontWork& W, const StitchConfig& cfg,
                   helper::PhaseEvents& ev, double[helper::PH_COUNT]) {
    rbrief_warp_v2<<<helper::div_up(cfg.max_keypoints * 32, WARP_BLOCK), WARP_BLOCK>>>(
        W.meta, W.lx, W.ly, W.f.angle, W.f.level, W.pat, W.f.desc, W.off + W.num_levels);
    ev.mark(helper::PH_DESC);
    CUDA_CHECK(cudaMemcpy(&W.n, W.off + W.num_levels, sizeof(int), cudaMemcpyDeviceToHost));
    ev.mark(helper::PH_D2H);
}

}  // namespace v2
