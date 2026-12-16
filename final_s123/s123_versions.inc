// ============================================================================
// Group 12 · Stage 1-3 · V0 (CPU) and V1-V3 (CUDA) on top of the midterm V0.
// Everything above this include (CPU V0 + V1 kernels + V3 Top-K kernels) comes
// from experiments/t4_midterm/bench.cu, which was checked bit-exact against the
// midterm V0. This file adds the new V1 naive Top-K, the V2 warp-per-keypoint
// kernels, the V3 divergence-free FAST/Harris and the benchmark driver.
// ============================================================================
#include <chrono>
#include <map>
#include <iomanip>
#include <cstdlib>

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2);} } while (0)

using helper::div_up;
static constexpr int L = 6;
static constexpr int MAXK = 4000;
static constexpr unsigned FULL = 0xffffffffu;

// ---------------------------------------------------------------------------
// V1 · Top-K, straightforward: one thread per (level, cell) + one per level
// ---------------------------------------------------------------------------
// Each thread partially selection-sorts the first m keys of its own cell, where
// m = per_cell + refill is the most this cell can contribute (same rule as V0).
__global__ void topk_cell_select_v1(const LevelSpecV3* __restrict__ levels,
                                    uint64_t* __restrict__ cell_keys,
                                    const int* __restrict__ cell_sizes,
                                    const int* __restrict__ level_offsets,
                                    int num_levels) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= num_levels * NUM_CELLS) return;
    const int l = g / NUM_CELLS, c = g % NUM_CELLS;
    const LevelSpecV3 lvl = levels[l];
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
    for (int i = 0; i < m; ++i) {            // loop length depends on the cell -> divergence
        int best = i; uint64_t bv = a[i];
        for (int j = i + 1; j < n; ++j) { const uint64_t v = a[j]; if (v < bv) { bv = v; best = j; } }
        a[best] = a[i]; a[i] = bv;
    }
}

// One thread per level: 40-way merge of the sorted cell heads, writes the
// selected keys in ascending key order = canonical (score desc, y asc, x asc).
__global__ void topk_level_merge_v1(const LevelSpecV3* __restrict__ levels,
                                    const uint64_t* __restrict__ cell_keys,
                                    const int* __restrict__ cell_sizes,
                                    const int* __restrict__ level_offsets,
                                    uint64_t* __restrict__ selected,
                                    int num_levels) {
    const int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= num_levels) return;
    const LevelSpecV3 lvl = levels[l];
    const int start = level_offsets[l];
    const int limit = level_offsets[l + 1] - start;
    if (limit <= 0) return;
    const int per_cell = max(1, div_up(lvl.quota, NUM_CELLS));
    const int* sizes = cell_sizes + l * NUM_CELLS;
    const uint64_t* lists = cell_keys + static_cast<size_t>(lvl.key_offset);
    int lo[NUM_CELLS], hi[NUM_CELLS], take[NUM_CELLS];
    int first = 0;
    for (int c = 0; c < NUM_CELLS; ++c) { take[c] = min(sizes[c], per_cell); first += take[c]; }
    const bool over = first > limit;
    const int picks = over ? limit : (limit - first);
    for (int c = 0; c < NUM_CELLS; ++c) {
        if (over) { lo[c] = 0; hi[c] = take[c]; take[c] = 0; }
        else      { lo[c] = take[c]; hi[c] = min(sizes[c], take[c] + picks); }
    }
    for (int k = 0; k < picks; ++k) {        // decide how many keys each cell gives
        int bc = -1; uint64_t bv = ~0ull;
        for (int c = 0; c < NUM_CELLS; ++c)
            if (lo[c] < hi[c]) { const uint64_t v = lists[static_cast<size_t>(c) * lvl.cell_cap + lo[c]]; if (v < bv) { bv = v; bc = c; } }
        if (bc < 0) break;
        ++lo[bc]; ++take[bc];
    }
    for (int c = 0; c < NUM_CELLS; ++c) lo[c] = 0;
    for (int k = 0; k < limit; ++k) {        // write the chosen keys in sorted order
        int bc = -1; uint64_t bv = ~0ull;
        for (int c = 0; c < NUM_CELLS; ++c)
            if (lo[c] < take[c]) { const uint64_t v = lists[static_cast<size_t>(c) * lvl.cell_cap + lo[c]]; if (v < bv) { bv = v; bc = c; } }
        if (bc < 0) break;
        ++lo[bc];
        selected[start + k] = bv;
    }
}

// ---------------------------------------------------------------------------
// V2 · one warp per keypoint
// ---------------------------------------------------------------------------
__global__ void ic_orientation_warp_v2(const LevelSpecV3* __restrict__ levels,
                                       const uint64_t* __restrict__ selected,
                                       const int* __restrict__ level_offsets,
                                       int num_levels, DeviceFeatures out,
                                       float* __restrict__ out_lx, float* __restrict__ out_ly) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;   // keypoint = warp
    const int lane = threadIdx.x & 31;
    if (i >= level_offsets[num_levels]) return;                    // uniform per warp
    int l = 0;
    while (l < num_levels - 1 && i >= level_offsets[l + 1]) ++l;
    const LevelSpecV3 lvl = levels[l];
    const uint64_t key = selected[i];
    const uint32_t pos = static_cast<uint32_t>(key & 0xffffffffull);
    const int x = static_cast<int>(pos % static_cast<uint32_t>(lvl.w));
    const int y = static_cast<int>(pos / static_cast<uint32_t>(lvl.w));
    const int dx = lane - ORB_PATCH_RADIUS;                        // lane 31 is always idle
    int m10 = 0, m01 = 0;
    for (int dy = -ORB_PATCH_RADIUS; dy <= ORB_PATCH_RADIUS; ++dy) {
        const int max_dx = static_cast<int>(sqrtf(static_cast<float>(ORB_PATCH_RADIUS * ORB_PATCH_RADIUS - dy * dy)));
        if (lane < 31 && abs(dx) <= max_dx) {                      // lanes outside the circle idle
            const int v = lvl.smooth[(y + dy) * lvl.w + x + dx];   // 31 consecutive bytes per warp
            m10 += dx * v; m01 += dy * v;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {                             // exact integer warp reduction
        m10 += __shfl_down_sync(FULL, m10, o);
        m01 += __shfl_down_sync(FULL, m01, o);
    }
    if (lane == 0) {
        out_lx[i] = static_cast<float>(x); out_ly[i] = static_cast<float>(y);
        out.x[i] = static_cast<float>(x) * lvl.scale; out.y[i] = static_cast<float>(y) * lvl.scale;
        out.score[i] = __uint_as_float(~static_cast<uint32_t>(key >> 32));
        out.level[i] = l;
        out.angle[i] = static_cast<float>(atan2(static_cast<double>(m01), static_cast<double>(m10)));
    }
}

__global__ void rbrief_warp_v2(helper::PyramidMeta pyr,
                               const float* __restrict__ kp_lx, const float* __restrict__ kp_ly,
                               const float* __restrict__ kp_angle, const int* __restrict__ kp_level,
                               const int8_t* __restrict__ pattern, uint32_t* __restrict__ out_desc,
                               const int* __restrict__ d_n) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (i >= *d_n) return;                       // count stays on the GPU (no D2H)
    int8_t pr[8][4];                             // this lane's 8 pairs, kept in registers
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
    uint32_t mine = 0;
#pragma unroll
    for (int wd = 0; wd < 8; ++wd) {
        const float p0 = pr[wd][0], p1 = pr[wd][1], p2 = pr[wd][2], p3 = pr[wd][3];
        int rx1 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p0)), __fmul_rn(sa, p1))));
        int ry1 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p0)), __fmul_rn(ca, p1))));
        int rx2 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p2)), __fmul_rn(sa, p3))));
        int ry2 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p2)), __fmul_rn(ca, p3))));
        rx1 = helper::clamp_i(rx1, 0, w - 1); ry1 = helper::clamp_i(ry1, 0, h - 1);
        rx2 = helper::clamp_i(rx2, 0, w - 1); ry2 = helper::clamp_i(ry2, 0, h - 1);
        const bool bit = img[ry1 * w + rx1] < img[ry2 * w + rx2];
        const uint32_t word = __ballot_sync(FULL, bit);          // bit j = lane j, no branch
        if (lane == wd) mine = word;
    }
    if (lane < 8) out_desc[static_cast<size_t>(i) * 8u + lane] = mine;   // 32 contiguous bytes
}

// ---------------------------------------------------------------------------
// V3 · FAST and Harris split at the divergence boundary
// ---------------------------------------------------------------------------
__global__ void fast_compact_v3(const uint8_t* __restrict__ raw, int w, int h, int border, int thr,
                                uint32_t* __restrict__ cand, int* __restrict__ n_cand, int cap) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
    const bool corner = x >= border && x < w - border && y >= border && y < h - border &&
                        helper::fast9(raw + y * w + x, w, thr);
    const unsigned mask = __ballot_sync(FULL, corner);          // every lane reaches this
    int base = 0;
    if (lane == 0 && mask) base = atomicAdd(n_cand, __popc(mask));   // 1 atomic per warp
    base = __shfl_sync(FULL, base, 0);
    if (corner) {
        const int idx = base + __popc(mask & ((1u << lane) - 1u));
        if (idx < cap) cand[idx] = static_cast<uint32_t>(y * w + x);
    }
}

__global__ void harris_dense_v3(const uint8_t* __restrict__ raw, int w,
                                const uint32_t* __restrict__ cand, const int* __restrict__ n_cand, int cap,
                                float* __restrict__ score_map, float harris_k) {
    const int n = min(*n_cand, cap);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint32_t pos = cand[i];                            // every lane holds a FAST corner
        const int x = static_cast<int>(pos % static_cast<uint32_t>(w));
        const int y = static_cast<int>(pos / static_cast<uint32_t>(w));
        const float r = harris_score_5x5_dev(raw, w, x, y, harris_k);
        if (r > 0.0f) score_map[pos] = r;                        // map was zeroed before
    }
}

__global__ void nms_bin_cells_warp_v3(const float* __restrict__ score_map, int w, int h, int border,
                                      uint64_t* __restrict__ cell_keys, int* __restrict__ cell_sizes,
                                      int cell_cap) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x + border;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + border;
    const int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
    float s = 0.0f;
    const bool keep = x < w - border && y < h - border && helper::is_nms3x3_max(score_map, w, x, y, s);
    int cell = -1;
    if (keep) {
        const int avail_w = w - 2 * border, avail_h = h - 2 * border;
        int gx = ((x - border) * GRID_X) / avail_w, gy = ((y - border) * GRID_Y) / avail_h;
        if (gx >= GRID_X) gx = GRID_X - 1;
        if (gy >= GRID_Y) gy = GRID_Y - 1;
        cell = gy * GRID_X + gx;
    }
    const unsigned peers = __match_any_sync(FULL, cell);       // lanes sharing the same cell
    if (keep) {
        const int leader = __ffs(peers) - 1;
        int base = 0;
        if (lane == leader) base = atomicAdd(&cell_sizes[cell], __popc(peers));   // 1 atomic per group
        base = __shfl_sync(peers, base, leader);
        const int slot = base + __popc(peers & ((1u << lane) - 1u));
        if (slot < cell_cap) {
            const uint32_t pos = static_cast<uint32_t>(y * w + x);
            cell_keys[static_cast<size_t>(cell) * cell_cap + slot] =
                (static_cast<uint64_t>(~__float_as_uint(s)) << 32) | static_cast<uint64_t>(pos);
        }
    }
}

// ---------------------------------------------------------------------------
// V4 · cut DRAM traffic that does not fit the 4 MB L2 of the T4
// ---------------------------------------------------------------------------
// (a) Stage 1 fused: gray (level 0) or bilinear downsample (levels 1..5) + Gaussian H + Gaussian V
//     in one kernel. The H result stays in shared memory as float, so the 4 B/pixel "tmp"
//     buffer is never written to / read back from DRAM. Same float operations and the same
//     border clamping as V0, so raw and smooth stay bit-exact.
static constexpr int FBX = 32, FBY = 8, FR = 4;              // 256 threads, each 4 output rows
static constexpr int FTW = FBX + 2 * GAUSSIAN_RADIUS;         // 38 tile columns
static constexpr int FTH = FBY * FR + 2 * GAUSSIAN_RADIUS;    // 38 tile rows

__device__ __forceinline__ uint8_t gray_at(const uint8_t* __restrict__ rgb, int w, int x, int y) {
    const int b = (y * w + x) * 3;
    return static_cast<uint8_t>(helper::clamp_i((77 * rgb[b] + 150 * rgb[b + 1] + 29 * rgb[b + 2] + 128) >> 8, 0, 255));
}
__device__ __forceinline__ uint8_t down_at(const uint8_t* __restrict__ src, int sw, int sh, int dw, int dh, int x, int y) {
    const float rx = static_cast<float>(sw) / static_cast<float>(dw);
    const float ry = static_cast<float>(sh) / static_cast<float>(dh);
    float sx = __fsub_rn(__fmul_rn(__fadd_rn(static_cast<float>(x), 0.5f), rx), 0.5f);
    float sy = __fsub_rn(__fmul_rn(__fadd_rn(static_cast<float>(y), 0.5f), ry), 0.5f);
    sx = helper::clamp_f(sx, 0.0f, static_cast<float>(sw - 1));
    sy = helper::clamp_f(sy, 0.0f, static_cast<float>(sh - 1));
    const int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
    const int x1 = (x0 + 1 < sw) ? (x0 + 1) : (sw - 1), y1 = (y0 + 1 < sh) ? (y0 + 1) : (sh - 1);
    const float fx = __fsub_rn(sx, static_cast<float>(x0)), fy = __fsub_rn(sy, static_cast<float>(y0));
    const uint8_t* r0 = src + y0 * sw; const uint8_t* r1 = src + y1 * sw;
    const float v00 = r0[x0], v10 = r0[x1], v01 = r1[x0], v11 = r1[x1];
    const float v0 = __fadd_rn(v00, __fmul_rn(fx, __fsub_rn(v10, v00)));
    const float v1 = __fadd_rn(v01, __fmul_rn(fx, __fsub_rn(v11, v01)));
    const int iv = static_cast<int>(__fadd_rn(__fadd_rn(v0, __fmul_rn(fy, __fsub_rn(v1, v0))), 0.5f));
    return static_cast<uint8_t>(helper::clamp_i(iv, 0, 255));
}

template <bool LEVEL0>
__global__ void __launch_bounds__(FBX * FBY) stage1_fused_v4(
        const uint8_t* __restrict__ src, int sw, int sh,      // RGB (level 0) or smooth of level-1
        uint8_t* __restrict__ raw, uint8_t* __restrict__ smooth, int w, int h) {
    __shared__ uint8_t s_raw[FTH][FTW];                       // 38 x 38 B = 1444 B
    __shared__ float s_h[FTH][FBX];                           // 38 x 32 x 4 B = 4864 B
    const int tid = threadIdx.y * FBX + threadIdx.x;
    const int x0 = blockIdx.x * FBX, y0 = blockIdx.y * FBY * FR;
    // 1) raw tile with a 3-pixel halo, clamped exactly like V0's separable filter
    for (int i = tid; i < FTH * FTW; i += FBX * FBY) {
        const int ty = i / FTW, tx = i % FTW;
        const int gx = helper::clamp_i(x0 + tx - GAUSSIAN_RADIUS, 0, w - 1);
        const int gy = helper::clamp_i(y0 + ty - GAUSSIAN_RADIUS, 0, h - 1);
        s_raw[ty][tx] = LEVEL0 ? gray_at(src, w, gx, gy) : down_at(src, sw, sh, w, h, gx, gy);
    }
    __syncthreads();
    // 2) horizontal pass for all 38 tile rows, kept in shared memory as float
    for (int i = tid; i < FTH * FBX; i += FBX * FBY) {
        const int ty = i / FBX, tx = i % FBX;
        float acc = 0.0f;
#pragma unroll
        for (int t = 0; t < 2 * GAUSSIAN_RADIUS + 1; ++t)
            acc = __fadd_rn(acc, __fmul_rn(ck[t], static_cast<float>(s_raw[ty][tx + t])));
        s_h[ty][tx] = acc;
    }
    __syncthreads();
    // 3) vertical pass, 4 output rows per thread; write raw (needed by FAST) and smooth
    const int x = x0 + threadIdx.x;
#pragma unroll
    for (int r = 0; r < FR; ++r) {
        const int ry = threadIdx.y + r * FBY, y = y0 + ry;
        if (x < w && y < h) {
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < 2 * GAUSSIAN_RADIUS + 1; ++t) acc = __fadd_rn(acc, __fmul_rn(ck[t], s_h[ry + t][threadIdx.x]));
            const int iv = static_cast<int>(__fadd_rn(acc, 0.5f));
            smooth[y * w + x] = static_cast<uint8_t>(helper::clamp_i(iv, 0, 255));
            raw[y * w + x] = s_raw[ry + GAUSSIAN_RADIUS][threadIdx.x + GAUSSIAN_RADIUS];
        }
    }
}

// (b) FAST pass writes the score map itself (0 for non-corners, coalesced), so V3's separate
//     cudaMemset over the whole float map is gone. Harris then overwrites only the corners.
__global__ void fast_compact_v4(const uint8_t* __restrict__ raw, int w, int h, int border, int thr,
                                uint32_t* __restrict__ cand, int* __restrict__ n_cand, int cap,
                                float* __restrict__ score_map) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
    const bool corner = x >= border && x < w - border && y >= border && y < h - border &&
                        helper::fast9(raw + y * w + x, w, thr);
    if (x < w && y < h) score_map[y * w + x] = 0.0f;
    const unsigned mask = __ballot_sync(FULL, corner);
    int base = 0;
    if (lane == 0 && mask) base = atomicAdd(n_cand, __popc(mask));
    base = __shfl_sync(FULL, base, 0);
    if (corner) {
        const int idx = base + __popc(mask & ((1u << lane) - 1u));
        if (idx < cap) cand[idx] = static_cast<uint32_t>(y * w + x);
    }
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
enum Ph { P_GRAY, P_DOWN, P_BLURH, P_BLURV, P_FUSED, P_DETECT, P_MEMSET, P_FASTA, P_HARRISB, P_NMS, P_TOPK,
          P_ORIENT, P_DESC, P_H2D, P_D2H, NPH };
static const char* PH_NAMES[NPH] = {"gray", "down", "blurH", "blurV", "s1fused", "detect", "memset", "fastA",
                                    "harrisB", "nms", "topk", "orient", "desc", "h2d", "d2h"};

struct Opt {
    int version = 1, runs = 5, warmup = 1, bx = 32, by = 4, wpb = 256, sort_t = 512;
    bool verify = true, occ = false, stats = false;
    std::string label = "pair", name = "";
};

static bool read_ppm(const std::string& path, ImageRGB& im) {
    std::ifstream in(path, std::ios::binary);
    std::string fmt; int mx = 0;
    if (!(in >> fmt >> im.width >> im.height >> mx) || fmt != "P6" || mx != 255) return false;
    in.get();
    im.data.resize(static_cast<size_t>(im.width) * im.height * 3);
    in.read(reinterpret_cast<char*>(im.data.data()), im.data.size());
    return static_cast<bool>(in);
}

template <class T> T* dalloc(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T) + 64)); return p; }

struct Events {
    cudaEvent_t e[96]; int tag[96]; int cnt = 0;
    Events() { for (auto& v : e) CK(cudaEventCreate(&v)); }
    void begin() { cnt = 0; CK(cudaEventRecord(e[0])); }
    void mark(int p) { tag[++cnt] = p; CK(cudaEventRecord(e[cnt])); }
    void finish(double* t) {
        CK(cudaGetLastError()); CK(cudaEventSynchronize(e[cnt]));
        for (int i = 1; i <= cnt; ++i) { float ms; CK(cudaEventElapsedTime(&ms, e[i - 1], e[i])); t[tag[i]] += ms; }
        cnt = 0;
    }
};

// Everything one image needs on the GPU; allocated once, before timing (same for V1-V3).
struct Work {
    int w[L], h[L]; float scale[L];
    uint8_t *rgb = nullptr, *raw[L], *smooth[L];
    float *tmp = nullptr, *score = nullptr, *weights = nullptr, *lx = nullptr, *ly = nullptr;
    int8_t* pat = nullptr;
    uint64_t *keys = nullptr, *sel = nullptr;
    int *counts = nullptr, *off = nullptr, *ncand = nullptr;
    uint32_t* cand = nullptr;
    LevelSpecV3* lv = nullptr;
    std::vector<LevelSpecV3> specs;
    helper::PyramidMeta meta{};
    DeviceFeatures f;
    int quota0 = 0, n = 0;
    size_t px0 = 0;
};

static void setup_work(Work& W, const std::vector<PyramidLevel>& cpu, const StitchConfig& cfg,
                       const float* k7, const int8_t* pat) {
    for (int l = 0; l < L; ++l) {
        W.w[l] = cpu[l].w; W.h[l] = cpu[l].h; W.scale[l] = cpu[l].scale;
        W.raw[l] = dalloc<uint8_t>(static_cast<size_t>(W.w[l]) * W.h[l]);
        W.smooth[l] = dalloc<uint8_t>(static_cast<size_t>(W.w[l]) * W.h[l]);
        W.meta.w[l] = W.w[l]; W.meta.h[l] = W.h[l]; W.meta.smooth[l] = W.smooth[l];
    }
    W.px0 = static_cast<size_t>(W.w[0]) * W.h[0];
    size_t total = 0;
    build_level_specs(W.w, W.h, W.scale, W.raw, W.smooth, L, cfg, W.specs, total);
    W.quota0 = W.specs[0].quota;
    W.lv = dalloc<LevelSpecV3>(L);
    CK(cudaMemcpy(W.lv, W.specs.data(), L * sizeof(LevelSpecV3), cudaMemcpyHostToDevice));
    W.rgb = dalloc<uint8_t>(W.px0 * 3);
    W.tmp = dalloc<float>(W.px0); W.score = dalloc<float>(W.px0);
    W.weights = dalloc<float>(7); CK(cudaMemcpy(W.weights, k7, 28, cudaMemcpyHostToDevice));
    W.pat = dalloc<int8_t>(1024); CK(cudaMemcpy(W.pat, pat, 1024, cudaMemcpyHostToDevice));
    W.keys = dalloc<uint64_t>(total); W.sel = dalloc<uint64_t>(MAXK);
    W.counts = dalloc<int>(L * NUM_CELLS); W.off = dalloc<int>(L + 1); W.ncand = dalloc<int>(L);
    W.cand = dalloc<uint32_t>(W.px0);
    W.lx = dalloc<float>(MAXK); W.ly = dalloc<float>(MAXK);
    W.f.x = dalloc<float>(MAXK); W.f.y = dalloc<float>(MAXK); W.f.angle = dalloc<float>(MAXK);
    W.f.score = dalloc<float>(MAXK); W.f.level = dalloc<int>(MAXK); W.f.desc = dalloc<uint32_t>(MAXK * 8);
}

struct HostFeat { std::vector<float> lx, ly, angle; std::vector<int> level; std::vector<uint32_t> desc; };

// One image through Stage 1-3 on the GPU. Adds per-phase milliseconds into t[].
static void run_gpu(const Opt& o, Work& W, const ImageRGB& im, const StitchConfig& cfg, Events& ev,
                    double* t, HostFeat* out, int num_sms) {
    const int v = o.version;
    const dim3 block(o.bx, o.by);
    // H2D: input image (pageable memory, as a basic version would do)
    ev.begin();
    CK(cudaMemcpy(W.rgb, im.data.data(), W.px0 * 3, cudaMemcpyHostToDevice));
    ev.mark(P_H2D);
    CK(cudaMemsetAsync(W.counts, 0, sizeof(int) * L * NUM_CELLS));
    CK(cudaMemsetAsync(W.ncand, 0, sizeof(int) * L));
    ev.mark(P_MEMSET);
    // ---------------- Stage 1 ----------------
    if (v == 4) {
        for (int l = 0; l < L; ++l) {
            const dim3 grid(div_up(W.w[l], FBX), div_up(W.h[l], FBY * FR));
            if (l == 0) stage1_fused_v4<true><<<grid, dim3(FBX, FBY)>>>(W.rgb, W.w[0], W.h[0], W.raw[0], W.smooth[0], W.w[0], W.h[0]);
            else stage1_fused_v4<false><<<grid, dim3(FBX, FBY)>>>(W.smooth[l - 1], W.w[l - 1], W.h[l - 1], W.raw[l], W.smooth[l], W.w[l], W.h[l]);
            ev.mark(P_FUSED);
        }
    }
    for (int l = 0; l < L && v != 4; ++l) {
        const int w = W.w[l], h = W.h[l];
        const dim3 grid(div_up(w, o.bx), div_up(h, o.by));
        if (l == 0) rgb_to_gray_v1<<<grid, block>>>(W.rgb, W.raw[0], w, h);
        else downsample_bilinear_v1<<<grid, block>>>(W.smooth[l - 1], W.w[l - 1], W.h[l - 1], W.raw[l], w, h);
        ev.mark(l == 0 ? P_GRAY : P_DOWN);
        if (v == 1) gaussian_blur_h_v1<<<grid, block>>>(W.raw[l], W.tmp, W.weights, w, h);
        else        gaussian_blur_h_const<<<grid, block>>>(W.raw[l], W.tmp, W.weights, w, h);
        ev.mark(P_BLURH);
        if (v == 1) gaussian_blur_v_v1<<<grid, block>>>(W.tmp, W.smooth[l], W.weights, w, h);
        else        gaussian_blur_v_const<<<grid, block>>>(W.tmp, W.smooth[l], W.weights, w, h);
        ev.mark(P_BLURV);
    }
    // ---------------- Stage 2: detection + NMS ----------------
    for (int l = 0; l < L; ++l) {
        const int w = W.w[l], h = W.h[l], b = cfg.border_margin;
        const dim3 grid(div_up(w, o.bx), div_up(h, o.by));
        const dim3 inside(div_up(w - 2 * b, o.bx), div_up(h - 2 * b, o.by));
        if (v <= 2) {
            harris_response_v1<<<grid, block>>>(W.raw[l], W.score, w, h, b, cfg.fast_threshold, cfg.harris_k);
            ev.mark(P_DETECT);
            nms_bin_cells_v3<<<inside, block>>>(W.score, w, h, b, W.keys + W.specs[l].key_offset,
                                                W.counts + l * NUM_CELLS, W.specs[l].cell_cap);
        } else {
            if (v == 3) {
                CK(cudaMemsetAsync(W.score, 0, sizeof(float) * w * h));
                ev.mark(P_MEMSET);
                fast_compact_v3<<<grid, block>>>(W.raw[l], w, h, b, cfg.fast_threshold, W.cand, W.ncand + l,
                                                 static_cast<int>(W.px0));
            } else {
                fast_compact_v4<<<grid, block>>>(W.raw[l], w, h, b, cfg.fast_threshold, W.cand, W.ncand + l,
                                                 static_cast<int>(W.px0), W.score);
            }
            ev.mark(P_FASTA);
            harris_dense_v3<<<num_sms * 8, 128>>>(W.raw[l], w, W.cand, W.ncand + l, static_cast<int>(W.px0),
                                                  W.score, cfg.harris_k);
            ev.mark(P_HARRISB);
            nms_bin_cells_warp_v3<<<inside, block>>>(W.score, w, h, b, W.keys + W.specs[l].key_offset,
                                                     W.counts + l * NUM_CELLS, W.specs[l].cell_cap);
        }
        ev.mark(P_NMS);
    }
    // ---------------- Stage 2: Top-K + orientation ----------------
    compute_level_offsets_v3<<<1, 1>>>(W.lv, L, W.counts, W.off);
    if (v == 1) {
        topk_cell_select_v1<<<div_up(L * NUM_CELLS, 32), 32>>>(W.lv, W.keys, W.counts, W.off, L);
        topk_level_merge_v1<<<1, 32>>>(W.lv, W.keys, W.counts, W.off, W.sel, L);
    } else {
        const int smem = 8 * helper::next_pow2(W.quota0);
        bitonic_sort_cells_v3<<<L * NUM_CELLS, o.sort_t>>>(W.lv, W.keys, W.counts);
        parallel_rank_merge_v3<<<L * NUM_CELLS, o.sort_t>>>(W.lv, W.keys, W.counts, W.off, W.sel);
        canonicalize_level_v3<<<L, o.sort_t, smem>>>(W.sel, W.off);
    }
    ev.mark(P_TOPK);
    if (v == 1) ic_orientation_scatter_v3<<<dim3(div_up(W.quota0, 128), L), 128>>>(W.lv, W.sel, W.off, W.f, W.lx, W.ly);
    else ic_orientation_warp_v2<<<div_up(MAXK * 32, o.wpb), o.wpb>>>(W.lv, W.sel, W.off, L, W.f, W.lx, W.ly);
    ev.mark(P_ORIENT);
    // ---------------- Stage 3 ----------------
    if (v == 1) {
        ev.finish(t);                                    // V1 needs n on the host to size the grid
        auto t0 = std::chrono::high_resolution_clock::now();
        CK(cudaMemcpy(&W.n, W.off + L, sizeof(int), cudaMemcpyDeviceToHost));
        t[P_D2H] += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        ev.begin();
        rbrief_describe_v1<<<div_up(W.n, 128), 128>>>(W.meta, W.lx, W.ly, W.f.angle, W.f.level, W.pat, W.f.desc, W.n);
    } else {
        rbrief_warp_v2<<<div_up(MAXK * 32, o.wpb), o.wpb>>>(W.meta, W.lx, W.ly, W.f.angle, W.f.level, W.pat, W.f.desc, W.off + L);
    }
    ev.mark(P_DESC);
    // D2H: features needed by Stage 4
    if (v != 1) CK(cudaMemcpy(&W.n, W.off + L, sizeof(int), cudaMemcpyDeviceToHost));
    static std::vector<uint32_t> hdesc(MAXK * 8); static std::vector<float> hx(MAXK), hy(MAXK), ha(MAXK);
    CK(cudaMemcpy(hdesc.data(), W.f.desc, W.n * 32, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hx.data(), W.f.x, W.n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy.data(), W.f.y, W.n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ha.data(), W.f.angle, W.n * 4, cudaMemcpyDeviceToHost));
    ev.mark(P_D2H);
    ev.finish(t);
    if (out) {
        const int n = W.n;
        out->lx.resize(n); out->ly.resize(n); out->angle.resize(n); out->level.resize(n); out->desc.resize(n * 8);
        CK(cudaMemcpy(out->lx.data(), W.lx, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out->ly.data(), W.ly, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out->angle.data(), W.f.angle, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out->level.data(), W.f.level, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out->desc.data(), W.f.desc, n * 32, cudaMemcpyDeviceToHost));
    }
}

// Bit-exact comparison with the CPU V0 output of the same image.
static bool verify(const char* tag, const Work& W, const std::vector<PyramidLevel>& cpu,
                   const std::vector<Keypoint>& kp, const std::vector<Descriptor256>& desc, const HostFeat& g) {
    int pyr_bad = 0;
    for (int l = 0; l < L; ++l) {
        const size_t n = static_cast<size_t>(W.w[l]) * W.h[l];
        std::vector<uint8_t> a(n), b(n);
        CK(cudaMemcpy(a.data(), W.raw[l], n, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), W.smooth[l], n, cudaMemcpyDeviceToHost));
        if (a != cpu[l].raw || b != cpu[l].smooth) ++pyr_bad;
    }
    const int n = static_cast<int>(g.lx.size());
    int pos_bad = 0, ang_bad = 0, bits = 0; long long max_ulp = 0;
    for (int i = 0; i < std::min(n, static_cast<int>(kp.size())); ++i) {
        if (kp[i].lx != g.lx[i] || kp[i].ly != g.ly[i] || kp[i].level != g.level[i]) ++pos_bad;
        if (kp[i].angle != g.angle[i]) {
            ++ang_bad;
            int32_t a, b; std::memcpy(&a, &kp[i].angle, 4); std::memcpy(&b, &g.angle[i], 4);
            const long long d = (a < 0) == (b < 0) ? std::llabs(static_cast<long long>(a) - b) : (1LL << 31);
            max_ulp = std::max(max_ulp, d);
        }
        for (int j = 0; j < 8; ++j) bits += __builtin_popcount(g.desc[i * 8 + j] ^ desc[i].words[j]);
    }
    // Angles come from atan2 of identical integer moments; CPU (glibc atan2f) and GPU (double atan2,
    // rounded to float) may differ in the last bit. Accept <= 1 ulp if every descriptor bit matches.
    const bool ok = pyr_bad == 0 && n == static_cast<int>(kp.size()) && pos_bad == 0 && bits == 0 && max_ulp <= 1;
    printf("VERIFY,%s,kp_cpu=%zu,kp_gpu=%d,pyramid_levels_diff=%d,kp_pos_diff=%d,angle_diff=%d,angle_max_ulp=%lld,"
           "desc_bits_diff=%d,%s\n", tag, kp.size(), n, pyr_bad, pos_bad, ang_bad, max_ulp, bits, ok ? "MATCH" : "MISMATCH");
    return ok;
}

// Counters for the divergence analysis, computed on the CPU pyramid (same data as the GPU).
static void print_stats(const char* tag, const std::vector<PyramidLevel>& pyr, const StitchConfig& cfg,
                        const Work& W) {
    std::vector<int> counts(L * NUM_CELLS);
    CK(cudaMemcpy(counts.data(), W.counts, counts.size() * 4, cudaMemcpyDeviceToHost));
    for (int l = 0; l < L; ++l) {
        const int w = pyr[l].w, h = pyr[l].h, b = cfg.border_margin;
        const uint8_t* img = pyr[l].raw.data();
        long long valid = 0, quick = 0, fast = 0, warps = 0, warps_corner = 0;
        for (int y = b; y < h - b; ++y) {
            for (int x0 = 0; x0 < w; x0 += 32) {            // one warp = 32 consecutive pixels of a row
                int in_warp = 0;
                for (int x = x0; x < std::min(x0 + 32, w); ++x) {
                    if (x < b || x >= w - b) continue;
                    ++valid;
                    const uint8_t* p = img + y * w + x;
                    const int c = *p, hi = c + cfg.fast_threshold, lo = c - cfg.fast_threshold;
                    const int a = p[-3 * w], bb = p[3], cc = p[3 * w], d = p[-3];
                    if ((a > hi) + (bb > hi) + (cc > hi) + (d > hi) >= 3 || (a < lo) + (bb < lo) + (cc < lo) + (d < lo) >= 3) ++quick;
                    if (helper::fast9(p, w, cfg.fast_threshold)) { ++fast; ++in_warp; }
                }
                ++warps; if (in_warp) ++warps_corner;
            }
        }
        int nms = 0, maxc = 0;
        for (int c = 0; c < NUM_CELLS; ++c) { nms += counts[l * NUM_CELLS + c]; maxc = std::max(maxc, counts[l * NUM_CELLS + c]); }
        printf("STATS,%s,level=%d,w=%d,h=%d,valid=%lld,quick_pass=%lld,fast=%lld,p=%.5f,warps=%lld,warps_with_corner=%lld,"
               "active_lanes_in_harris=%.2f,nms=%d,max_cell=%d,cell_cap=%d,quota=%d\n",
               tag, l, w, h, valid, quick, fast, valid ? double(fast) / valid : 0.0, warps, warps_corner,
               warps_corner ? double(fast) / warps_corner : 0.0, nms, maxc, W.specs[l].cell_cap, W.specs[l].quota);
    }
}

template <class K>
static void occ_row(const char* name, K kernel, int threads, size_t smem = 0) {
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, kernel));
    int blocks = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, smem));
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("OCC,%s,threads=%d,regs=%d,static_smem=%zu,dyn_smem=%zu,local=%zu,blocks_per_sm=%d,occupancy=%.1f%%\n",
           name, threads, a.numRegs, a.sharedSizeBytes, smem, a.localSizeBytes, blocks,
           100.0 * blocks * threads / p.maxThreadsPerMultiProcessor);
}

static void print_occupancy(const Opt& o, int quota0) {
    const int t = o.bx * o.by;
    occ_row("rgb_to_gray_v1", rgb_to_gray_v1, t);
    occ_row("downsample_bilinear_v1", downsample_bilinear_v1, t);
    occ_row("gaussian_blur_h_v1", gaussian_blur_h_v1, t);
    occ_row("gaussian_blur_v_v1", gaussian_blur_v_v1, t);
    occ_row("gaussian_blur_h_const", gaussian_blur_h_const, t);
    occ_row("gaussian_blur_v_const", gaussian_blur_v_const, t);
    occ_row("harris_response_v1", harris_response_v1, t);
    occ_row("nms_bin_cells_v3", nms_bin_cells_v3, t);
    occ_row("topk_cell_select_v1", topk_cell_select_v1, 32);
    occ_row("topk_level_merge_v1", topk_level_merge_v1, 32);
    occ_row("ic_orientation_scatter_v3", ic_orientation_scatter_v3, 128);
    occ_row("rbrief_describe_v1", rbrief_describe_v1, 128);
    occ_row("bitonic_sort_cells_v3", bitonic_sort_cells_v3, o.sort_t);
    occ_row("parallel_rank_merge_v3", parallel_rank_merge_v3, o.sort_t);
    occ_row("canonicalize_level_v3", canonicalize_level_v3, o.sort_t, 8 * helper::next_pow2(quota0));
    occ_row("ic_orientation_warp_v2", ic_orientation_warp_v2, o.wpb);
    occ_row("rbrief_warp_v2", rbrief_warp_v2, o.wpb);
    occ_row("fast_compact_v3", fast_compact_v3, t);
    occ_row("harris_dense_v3", harris_dense_v3, 128);
    occ_row("nms_bin_cells_warp_v3", nms_bin_cells_warp_v3, t);
    occ_row("stage1_fused_v4<level0>", stage1_fused_v4<true>, FBX * FBY);
    occ_row("stage1_fused_v4<level>0>", stage1_fused_v4<false>, FBX * FBY);
    occ_row("fast_compact_v4", fast_compact_v4, t);
}

int main(int argc, char** argv) {
    Opt o; std::vector<std::string> files, cfg_specs; std::vector<Opt> cfgs;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--version") o.version = std::stoi(next());
        else if (a == "--runs") o.runs = std::stoi(next());
        else if (a == "--warmup") o.warmup = std::stoi(next());
        else if (a == "--bx") o.bx = std::stoi(next());
        else if (a == "--by") o.by = std::stoi(next());
        else if (a == "--wpb") o.wpb = std::stoi(next());
        else if (a == "--sort-threads") o.sort_t = std::stoi(next());
        else if (a == "--label") o.label = next();
        else if (a == "--no-verify") o.verify = false;
        else if (a == "--occ") o.occ = true;
        else if (a == "--stats") o.stats = true;
        else if (a == "--cfg") cfg_specs.push_back(next());   // name:version:bx:by:wpb
        else files.push_back(a);
    }
    if (files.size() != 2 || o.version < 0 || o.version > 4 || (o.bx * o.by) % 32 != 0) {
        fprintf(stderr, "usage: s123 left.ppm right.ppm --version 0|1|2|3|4 [--runs N] [--warmup N] [--bx X --by Y]"
                        " [--wpb T] [--sort-threads T] [--label S] [--no-verify] [--occ] [--stats]\n");
        return 1;
    }
    for (const auto& sp : cfg_specs) {
        Opt c = o; char name[64] = {0};
        if (sscanf(sp.c_str(), "%63[^:]:%d:%d:%d:%d", name, &c.version, &c.bx, &c.by, &c.wpb) != 5) { fprintf(stderr, "bad --cfg %s\n", sp.c_str()); return 1; }
        c.name = name; cfgs.push_back(c);
    }
    ImageRGB img[2];
    for (int k = 0; k < 2; ++k) if (!read_ppm(files[k], img[k])) { fprintf(stderr, "cannot read %s\n", files[k].c_str()); return 1; }
    StitchConfig cfg;
    int8_t pat[256][4]; get_brief_pattern(pat);
    const float k7[7] = {.032946f, .097782f, .196550f, .245444f, .196550f, .097782f, .032946f};

    // CPU V0 reference (also the V0 timing when --version 0)
    std::vector<PyramidLevel> cpu[2]; std::vector<Keypoint> kp[2]; std::vector<Descriptor256> desc[2];
    auto run_cpu = [&](double* t) {
        for (int k = 0; k < 2; ++k) {
            auto t0 = std::chrono::high_resolution_clock::now();
            build_pyramid(img[k], cfg, cpu[k]);
            auto t1 = std::chrono::high_resolution_clock::now();
            detect_keypoints(cpu[k], cfg, kp[k]);
            auto t2 = std::chrono::high_resolution_clock::now();
            compute_descriptors(cpu[k], kp[k], pat, desc[k]);
            auto t3 = std::chrono::high_resolution_clock::now();
            if (t) {
                t[0] += std::chrono::duration<double, std::milli>(t1 - t0).count();
                t[1] += std::chrono::duration<double, std::milli>(t2 - t1).count();
                t[2] += std::chrono::duration<double, std::milli>(t3 - t2).count();
            }
        }
    };
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU,%s,sm_%d%d,SMs=%d,L2=%dKB,smem_per_SM=%zuKB,version=%d,label=%s,size=%dx%d,block=%dx%d,wpb=%d\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1024,
           prop.sharedMemPerMultiprocessor / 1024, o.version, o.label.c_str(), img[0].width, img[0].height,
           o.bx, o.by, o.wpb);

    const char* hdr = "ROW,cfg,version,label,run,S1,S2,S3,S123,h2d,d2h,e2e";
    if (cfgs.empty()) { Opt c = o; c.name = "V" + std::to_string(o.version); cfgs.push_back(c); }
    if (cfgs.size() == 1 && cfgs[0].version == 0) {
        printf("%s\n", hdr);
        for (int r = -o.warmup; r < o.runs; ++r) {
            double t[3] = {0, 0, 0};
            auto t0 = std::chrono::high_resolution_clock::now();
            run_cpu(t);
            const double e2e = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
            if (r >= 0) printf("ROW,V0,0,%s,%d,%.4f,%.4f,%.4f,%.4f,0,0,%.4f\n", o.label.c_str(), r, t[0], t[1], t[2], t[0] + t[1] + t[2], e2e);
        }
        printf("KP,%s,%zu,%zu\n", o.label.c_str(), kp[0].size(), kp[1].size());
        return 0;
    }
    for (auto& c : cfgs) if (c.version < 1 || c.version > 4 || (c.bx * c.by) % 32 || c.wpb % 32) { fprintf(stderr, "bad cfg %s\n", c.name.c_str()); return 1; }

    run_cpu(nullptr);                                     // reference features for verification
    Work W[2]; Events ev;
    for (int k = 0; k < 2; ++k) setup_work(W[k], cpu[k], cfg, k7, &pat[0][0]);
    CK(cudaMemcpyToSymbol(ck, k7, sizeof(k7)));
    if (o.occ) print_occupancy(o, W[0].quota0);

    // Every run executes all configurations, in a rotating order, so clock/thermal drift of the
    // shared Colab T4 hits every configuration equally.
    printf("%s", hdr); for (int p = 0; p < NPH; ++p) printf(",%s", PH_NAMES[p]); printf("\n");
    bool all_ok = true;
    const int nc = static_cast<int>(cfgs.size());
    for (int r = -o.warmup; r < o.runs; ++r) {
        for (int j = 0; j < nc; ++j) {
            const Opt& c = cfgs[(j + (r < 0 ? 0 : r)) % nc];
            double t[NPH] = {0};
            CK(cudaDeviceSynchronize());
            auto t0 = std::chrono::high_resolution_clock::now();
            HostFeat g[2];
            const bool check = c.verify && r == o.runs - 1;
            for (int k = 0; k < 2; ++k) run_gpu(c, W[k], img[k], cfg, ev, t, check ? &g[k] : nullptr, prop.multiProcessorCount);
            CK(cudaDeviceSynchronize());
            const double e2e = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
            const double s1 = t[P_GRAY] + t[P_DOWN] + t[P_BLURH] + t[P_BLURV] + t[P_FUSED];
            const double s2 = t[P_DETECT] + t[P_MEMSET] + t[P_FASTA] + t[P_HARRISB] + t[P_NMS] + t[P_TOPK] + t[P_ORIENT];
            const double s3 = t[P_DESC];
            if (r >= 0) {
                printf("ROW,%s,%d,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f", c.name.c_str(), c.version, o.label.c_str(), r,
                       s1, s2, s3, s1 + s2 + s3, t[P_H2D], t[P_D2H], e2e);
                for (int p = 0; p < NPH; ++p) printf(",%.4f", t[p]);
                printf("\n");
            }
            if (check)
                for (int k = 0; k < 2; ++k) {
                    const std::string tag = o.label + "_" + c.name + (k ? "_B" : "_A");
                    all_ok &= verify(tag.c_str(), W[k], cpu[k], kp[k], desc[k], g[k]);
                }
        }
    }
    if (o.stats) for (int k = 0; k < 2; ++k) print_stats((o.label + (k ? "_B" : "_A")).c_str(), cpu[k], cfg, W[k]);
    return all_ok ? 0 : 3;
}
