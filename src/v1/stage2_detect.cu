/**
 * @file v1/stage2_detect.cu
 * @brief V1 Stage 2 (Basic CUDA): FAST-9 + Harris 5x5 per pixel, 3x3 NMS binning into 8x5 cells,
 *        1-thread/cell Top-K selection & 1-thread/level merge, and 1-thread/keypoint IC orientation.
 */

#include "internal.cuh"
#include "helper/fast9.h"

namespace v1 {

using helper::GRID_X;
using helper::GRID_Y;
using helper::NUM_CELLS;
using helper::LevelSpec;
using helper::div_up;

__global__ void harris_response_v1(
    const uint8_t* __restrict__ raw,
    float* __restrict__ score_map,
    int w, int h, int border, int fast_threshold, float harris_k) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float score = 0.0f;
    if (x >= border && x < w - border && y >= border && y < h - border &&
        (fast_threshold < 0 || helper::fast9(raw + y * w + x, w, fast_threshold))) {
        const float r = helper::harris_score_5x5_dev(raw, w, x, y, harris_k);
        if (r > 0.0f) score = r;
    }
    score_map[y * w + x] = score;
}

__global__ void nms_bin_cells_v3(
    const float* __restrict__ score_map,
    int w, int h, int border,
    uint64_t* __restrict__ cell_keys,
    int* __restrict__ cell_sizes,
    int cell_cap) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x + border;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + border;
    if (x >= w - border || y >= h - border) return;

    float s = 0.0f;
    if (!helper::is_nms3x3_max(score_map, w, x, y, s)) return;

    const int avail_w = w - 2 * border;
    const int avail_h = h - 2 * border;
    int gx = ((x - border) * GRID_X) / avail_w;
    int gy = ((y - border) * GRID_Y) / avail_h;
    if (gx >= GRID_X) gx = GRID_X - 1;
    if (gy >= GRID_Y) gy = GRID_Y - 1;
    const int cell = gy * GRID_X + gx;

    const int slot = atomicAdd(&cell_sizes[cell], 1);
    if (slot < cell_cap) {
        const uint32_t pos = static_cast<uint32_t>(y * w + x);
        const uint64_t key = (static_cast<uint64_t>(~__float_as_uint(s)) << 32) |
                             static_cast<uint64_t>(pos);
        cell_keys[static_cast<size_t>(cell) * cell_cap + slot] = key;
    }
}

__global__ void compute_level_offsets_v3(
    const LevelSpec* __restrict__ levels,
    int num_levels,
    int* __restrict__ cell_sizes,
    int* __restrict__ out_offsets) {
    int total = 0;
    out_offsets[0] = 0;
    for (int l = 0; l < num_levels; ++l) {
        const int cap = levels[l].cell_cap;
        int lvl_cnt = 0;
        for (int c = 0; c < NUM_CELLS; ++c) {
            int sz = cell_sizes[l * NUM_CELLS + c];
            if (sz > cap) {
                sz = cap;
                cell_sizes[l * NUM_CELLS + c] = cap;
            }
            lvl_cnt += sz;
        }
        const int kept = (lvl_cnt < levels[l].quota) ? lvl_cnt : levels[l].quota;
        total += kept;
        out_offsets[l + 1] = total;
    }
}

// V1 Top-K: one thread per (level, cell) partial selection-sort
__global__ void topk_cell_select_v1(
    const LevelSpec* __restrict__ levels,
    uint64_t* __restrict__ cell_keys,
    const int* __restrict__ cell_sizes,
    const int* __restrict__ level_offsets,
    int num_levels) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= num_levels * NUM_CELLS) return;
    const int l = g / NUM_CELLS, c = g % NUM_CELLS;
    const LevelSpec lvl = levels[l];
    const int limit = level_offsets[l + 1] - level_offsets[l];
    if (limit <= 0) return;

    const int per_cell = max(1, div_up(lvl.quota, NUM_CELLS));
    const int* sizes = cell_sizes + l * NUM_CELLS;
    int first = 0;
    for (int k = 0; k < NUM_CELLS; ++k) first += min(sizes[k], per_cell);
    const int refill = max(0, limit - first);
    const int n = sizes[c];
    const int m = min(n, per_cell + refill);

    uint64_t* a = cell_keys + static_cast<size_t>(lvl.key_offset) + static_cast<size_t>(c) * lvl.cell_cap;
    for (int i = 0; i < m; ++i) {
        int best = i;
        uint64_t bv = a[i];
        for (int j = i + 1; j < n; ++j) {
            const uint64_t v = a[j];
            if (v < bv) { bv = v; best = j; }
        }
        a[best] = a[i];
        a[i] = bv;
    }
}

// V1 Top-K: one thread per level 40-way merge in canonical ascending key order
__global__ void topk_level_merge_v1(
    const LevelSpec* __restrict__ levels,
    const uint64_t* __restrict__ cell_keys,
    const int* __restrict__ cell_sizes,
    const int* __restrict__ level_offsets,
    uint64_t* __restrict__ selected,
    int num_levels) {
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= num_levels) return;
    const LevelSpec lvl = levels[l];
    const int start = level_offsets[l];
    const int limit = level_offsets[l + 1] - start;
    if (limit <= 0) return;

    const int per_cell = max(1, div_up(lvl.quota, NUM_CELLS));
    const int* sizes = cell_sizes + l * NUM_CELLS;
    const uint64_t* lists = cell_keys + static_cast<size_t>(lvl.key_offset);
    int lo[NUM_CELLS], hi[NUM_CELLS], take[NUM_CELLS];
    int first = 0;
    for (int c = 0; c < NUM_CELLS; ++c) {
        take[c] = min(sizes[c], per_cell);
        first += take[c];
    }
    const bool over = first > limit;
    const int picks = over ? limit : (limit - first);
    for (int c = 0; c < NUM_CELLS; ++c) {
        if (over) { lo[c] = 0; hi[c] = take[c]; take[c] = 0; }
        else      { lo[c] = take[c]; hi[c] = min(sizes[c], take[c] + picks); }
    }
    for (int k = 0; k < picks; ++k) {
        int bc = -1;
        uint64_t bv = ~0ull;
        for (int c = 0; c < NUM_CELLS; ++c) {
            if (lo[c] < hi[c]) {
                const uint64_t v = lists[static_cast<size_t>(c) * lvl.cell_cap + lo[c]];
                if (v < bv) { bv = v; bc = c; }
            }
        }
        if (bc < 0) break;
        ++lo[bc];
        ++take[bc];
    }
    for (int c = 0; c < NUM_CELLS; ++c) lo[c] = 0;
    for (int k = 0; k < limit; ++k) {
        int bc = -1;
        uint64_t bv = ~0ull;
        for (int c = 0; c < NUM_CELLS; ++c) {
            if (lo[c] < take[c]) {
                const uint64_t v = lists[static_cast<size_t>(c) * lvl.cell_cap + lo[c]];
                if (v < bv) { bv = v; bc = c; }
            }
        }
        if (bc < 0) break;
        ++lo[bc];
        selected[start + k] = bv;
    }
}

// 1-thread/keypoint Intensity Centroid orientation + SoA scatter
__global__ void ic_orientation_scatter_v3(
    const LevelSpec* __restrict__ levels,
    const uint64_t* __restrict__ selected,
    const int* __restrict__ level_offsets,
    DeviceFeatures out,
    float* __restrict__ out_lx,
    float* __restrict__ out_ly) {
    const int l = blockIdx.y;
    const int start = level_offsets[l];
    const int end = level_offsets[l + 1];
    const int i = start + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= end) return;

    const LevelSpec lvl = levels[l];
    const uint64_t key = selected[i];
    const uint32_t pos = static_cast<uint32_t>(key & 0xffffffffull);
    const int x = static_cast<int>(pos % static_cast<uint32_t>(lvl.w));
    const int y = static_cast<int>(pos / static_cast<uint32_t>(lvl.w));

    out_lx[i] = static_cast<float>(x);
    out_ly[i] = static_cast<float>(y);
    out.x[i] = static_cast<float>(x) * lvl.scale;
    out.y[i] = static_cast<float>(y) * lvl.scale;
    out.score[i] = __uint_as_float(~static_cast<uint32_t>(key >> 32));
    out.level[i] = l;
    out.angle[i] = helper::compute_ic_angle(lvl.smooth, lvl.w, x, y);
}

void launch_stage2_detect(helper::FrontWork& W, const StitchConfig& cfg,
                          int, helper::PhaseEvents& ev) {
    const int bx = cfg.front_bx, by = cfg.front_by;
    const dim3 block(bx, by);
    const int b = cfg.border_margin;
    for (int l = 0; l < W.num_levels; ++l) {
        const int w = W.w[l], h = W.h[l];
        const dim3 grid(div_up(w, bx), div_up(h, by));
        const dim3 inside(div_up(w - 2 * b, bx), div_up(h - 2 * b, by));
        harris_response_v1<<<grid, block>>>(
            W.raw[l], W.score, w, h, b, cfg.fast_threshold, cfg.harris_k);
        ev.mark(helper::PH_DETECT);
        nms_bin_cells_v3<<<inside, block>>>(
            W.score, w, h, b, W.keys + W.specs[l].key_offset,
            W.counts + l * NUM_CELLS, W.specs[l].cell_cap);
        ev.mark(helper::PH_NMS);
    }
}

void launch_stage2_offsets(helper::FrontWork& W) {
    compute_level_offsets_v3<<<1, 1>>>(W.lv, W.num_levels, W.counts, W.off);
}

void launch_stage2_topk_orient(helper::FrontWork& W, const StitchConfig&,
                               helper::PhaseEvents& ev) {
    const int L = W.num_levels;
    launch_stage2_offsets(W);
    topk_cell_select_v1<<<div_up(L * NUM_CELLS, 32), 32>>>(W.lv, W.keys, W.counts, W.off, L);
    topk_level_merge_v1<<<1, 32>>>(W.lv, W.keys, W.counts, W.off, W.sel, L);
    ev.mark(helper::PH_TOPK);
    ic_orientation_scatter_v3<<<dim3(div_up(W.quota0, 128), L), 128>>>(
        W.lv, W.sel, W.off, W.f, W.lx, W.ly);
    ev.mark(helper::PH_ORIENT);
}

}  // namespace v1
