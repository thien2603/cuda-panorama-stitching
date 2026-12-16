/**
 * @file v4/stage2_detect.cu
 * @brief V4 Stage 2: FAST-9 compaction zeros score_map inline (coalesced), eliminating V3's
 *        separate cudaMemset pass, then reuses V3 dense Harris and warp-aggregated NMS.
 */

#include "internal.cuh"
#include "helper/fast9.h"

namespace v4 {

static constexpr unsigned FULL_MASK = 0xffffffffu;

__global__ void fast_compact_v4(
    const uint8_t* __restrict__ raw, int w, int h, int border, int thr,
    uint32_t* __restrict__ cand, int* __restrict__ n_cand, int cap,
    float* __restrict__ score_map) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
    const bool corner = x >= border && x < w - border && y >= border && y < h - border &&
                        helper::fast9(raw + y * w + x, w, thr);
    if (x < w && y < h) score_map[y * w + x] = 0.0f;

    const unsigned mask = __ballot_sync(FULL_MASK, corner);
    int base = 0;
    if (lane == 0 && mask) base = atomicAdd(n_cand, __popc(mask));
    base = __shfl_sync(FULL_MASK, base, 0);
    if (corner) {
        const int idx = base + __popc(mask & ((1u << lane) - 1u));
        if (idx < cap) cand[idx] = static_cast<uint32_t>(y * w + x);
    }
}

void launch_stage2_detect(helper::FrontWork& W, const StitchConfig& cfg,
                          int num_sms, helper::PhaseEvents& ev) {
    const int bx = cfg.front_bx, by = cfg.front_by;
    const dim3 block(bx, by);
    const int b = cfg.border_margin;
    for (int l = 0; l < W.num_levels; ++l) {
        const int w = W.w[l], h = W.h[l];
        const dim3 grid(helper::div_up(w, bx), helper::div_up(h, by));
        fast_compact_v4<<<grid, block>>>(
            W.raw[l], w, h, b, cfg.fast_threshold, W.cand, W.ncand + l,
            static_cast<int>(W.px0), W.score);
        ev.mark(helper::PH_FAST_A);
        v3::launch_stage2_harris_and_nms(W, l, cfg, num_sms, ev);
    }
}

}  // namespace v4
