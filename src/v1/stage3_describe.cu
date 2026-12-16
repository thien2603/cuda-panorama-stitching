/**
 * @file v1/stage3_describe.cu
 * @brief V1 Stage 3 (Basic CUDA): 1-thread-per-keypoint 256-bit rotated BRIEF descriptor.
 */

#include "internal.cuh"

namespace v1 {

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

            if (img[ry1 * w + rx1] < img[ry2 * w + rx2]) {
                bits |= (1u << bit);
            }
        }
        dst[word] = bits;
    }
}

void launch_stage3(helper::FrontWork& W, const StitchConfig&,
                   helper::PhaseEvents& ev, double ph_ms[helper::PH_COUNT]) {
    // V1 syncs keypoint count back to host to size the Stage 3 launch grid
    ev.finish(ph_ms);
    auto t0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(&W.n, W.off + W.num_levels, sizeof(int), cudaMemcpyDeviceToHost));
    ph_ms[helper::PH_D2H] += std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();

    ev.begin();
    if (W.n > 0) {
        rbrief_describe_v1<<<helper::div_up(W.n, 128), 128>>>(
            W.meta, W.lx, W.ly, W.f.angle, W.f.level, W.pat, W.f.desc, W.n);
    }
    ev.mark(helper::PH_DESC);
}

}  // namespace v1
