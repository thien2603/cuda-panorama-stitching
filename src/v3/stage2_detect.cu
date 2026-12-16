/**
 * @file v3/stage2_detect.cu
 * @brief V3 Stage 2: Splits FAST-9 and Harris 5x5 at the warp divergence boundary
 *        (__ballot_sync compaction -> dense Harris -> warp-aggregated NMS via __match_any_sync).
 */

#include "internal.cuh"
#include "helper/fast9.h"

namespace v3 {

using helper::GRID_X;
using helper::GRID_Y;
using helper::NUM_CELLS;
using helper::div_up;

static constexpr unsigned FULL_MASK = 0xffffffffu;

__global__ void fast_compact_v3(
    const uint8_t* __restrict__ raw, int w, int h, int border, int thr,
    uint32_t* __restrict__ cand, int* __restrict__ n_cand, int cap) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
    const bool corner = x >= border && x < w - border && y >= border && y < h - border &&
                        helper::fast9(raw + y * w + x, w, thr);

    const unsigned mask = __ballot_sync(FULL_MASK, corner);
    int base = 0;
    if (lane == 0 && mask) base = atomicAdd(n_cand, __popc(mask));
    base = __shfl_sync(FULL_MASK, base, 0);
    if (corner) {
        const int idx = base + __popc(mask & ((1u << lane) - 1u));
        if (idx < cap) cand[idx] = static_cast<uint32_t>(y * w + x);
    }
}

__global__ void harris_dense_v3(
    const uint8_t* __restrict__ raw, int w,
    const uint32_t* __restrict__ cand, const int* __restrict__ n_cand, int cap,
    float* __restrict__ score_map, float harris_k) {
    const int n = min(*n_cand, cap);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint32_t pos = cand[i];
        const int x = static_cast<int>(pos % static_cast<uint32_t>(w));
        const int y = static_cast<int>(pos / static_cast<uint32_t>(w));
        const float r = helper::harris_score_5x5_dev(raw, w, x, y, harris_k);
        if (r > 0.0f) score_map[pos] = r;
    }
}

__global__ void nms_bin_cells_warp_v3(
    const float* __restrict__ score_map, int w, int h, int border,
    uint64_t* __restrict__ cell_keys, int* __restrict__ cell_sizes,
    int cell_cap) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x + border;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + border;
    const int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;

    float s = 0.0f;
    const bool keep = x < w - border && y < h - border &&
                      helper::is_nms3x3_max(score_map, w, x, y, s);
    int cell = -1;
    if (keep) {
        const int avail_w = w - 2 * border, avail_h = h - 2 * border;
        int gx = ((x - border) * GRID_X) / avail_w;
        int gy = ((y - border) * GRID_Y) / avail_h;
        if (gx >= GRID_X) gx = GRID_X - 1;
        if (gy >= GRID_Y) gy = GRID_Y - 1;
        cell = gy * GRID_X + gx;
    }

    const unsigned peers = __match_any_sync(FULL_MASK, cell);
    if (keep) {
        const int leader = __ffs(peers) - 1;
        int base = 0;
        if (lane == leader) base = atomicAdd(&cell_sizes[cell], __popc(peers));
        base = __shfl_sync(peers, base, leader);
        const int slot = base + __popc(peers & ((1u << lane) - 1u));
        if (slot < cell_cap) {
            const uint32_t pos = static_cast<uint32_t>(y * w + x);
            cell_keys[static_cast<size_t>(cell) * cell_cap + slot] =
                (static_cast<uint64_t>(~__float_as_uint(s)) << 32) | static_cast<uint64_t>(pos);
        }
    }
}

void launch_stage2_harris_and_nms(helper::FrontWork& W, int l, const StitchConfig& cfg,
                                  int num_sms, helper::PhaseEvents& ev) {
    const int w = W.w[l], h = W.h[l], b = cfg.border_margin;
    const int bx = cfg.front_bx, by = cfg.front_by;
    const dim3 block(bx, by);
    const dim3 inside(div_up(w - 2 * b, bx), div_up(h - 2 * b, by));

    harris_dense_v3<<<num_sms * 8, 128>>>(
        W.raw[l], w, W.cand, W.ncand + l, static_cast<int>(W.px0), W.score, cfg.harris_k);
    ev.mark(helper::PH_HARRIS_B);
    nms_bin_cells_warp_v3<<<inside, block>>>(
        W.score, w, h, b, W.keys + W.specs[l].key_offset,
        W.counts + l * NUM_CELLS, W.specs[l].cell_cap);
    ev.mark(helper::PH_NMS);
}

void launch_stage2_detect(helper::FrontWork& W, const StitchConfig& cfg,
                          int num_sms, helper::PhaseEvents& ev) {
    const int bx = cfg.front_bx, by = cfg.front_by;
    const dim3 block(bx, by);
    const int b = cfg.border_margin;
    for (int l = 0; l < W.num_levels; ++l) {
        const int w = W.w[l], h = W.h[l];
        const dim3 grid(div_up(w, bx), div_up(h, by));
        CUDA_CHECK(cudaMemsetAsync(W.score, 0, sizeof(float) * static_cast<size_t>(w) * static_cast<size_t>(h)));
        ev.mark(helper::PH_MEMSET);
        fast_compact_v3<<<grid, block>>>(
            W.raw[l], w, h, b, cfg.fast_threshold, W.cand, W.ncand + l, static_cast<int>(W.px0));
        ev.mark(helper::PH_FAST_A);
        launch_stage2_harris_and_nms(W, l, cfg, num_sms, ev);
    }
}

}  // namespace v3
