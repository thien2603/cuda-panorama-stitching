/**
 * @file vfront/front.cu
 * @brief Stage 1-3 CUDA front-ends V1-V4 of Group 12 (Thien), plugged into the shared
 *        pipeline registry so `./stitch --version N` runs front VN + back VN.
 *        All versions compute exactly the midterm V0 algorithm (src/vfront/midterm_cpu.h);
 *        measured and verified on Colab Tesla T4 (see Group12_Kich_ban_V0_V3_T4.md).
 *
 *   V1  basic CUDA: 1 thread / pixel (32x4 blocks), 1 thread / grid cell Top-K,
 *       1 thread / keypoint orientation and BRIEF, global memory only.
 *   V2  grid size: Top-K as bitonic sort + parallel rank merge (512 threads / cell),
 *       1 warp / keypoint for orientation (shfl) and BRIEF (ballot); Gaussian weights in
 *       __constant__; keypoint count stays on the GPU.
 *   V3  divergence: FAST and Harris split into two kernels with ballot compaction,
 *       warp-aggregated NMS atomics (__match_any_sync).
 *   V4  DRAM traffic: Stage 1 fused in shared memory (no float tmp buffer in DRAM),
 *       FAST writes the score map itself (no cudaMemset). Keeps the RGB image resident
 *       for the V4 back-end (Stage 6 reuses it).
 */
#include "common.h"
#include "cuda_utils.cuh"
#include "versions.h"
#include "helper/pyramid.cuh"
#include "v4/internal.cuh"
#include "vfront/midterm_cpu.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2);} } while (0)

namespace s123 {

// ============================================================================
// Kernels shared by V1-V4 (V1 basic kernels, constant-memory variants, bitonic Top-K)
// ============================================================================
constexpr int ORB_PATCH_RADIUS=15, GAUSSIAN_RADIUS=3;
namespace helper {
__device__ int clamp_i(int x,int a,int b){return min(max(x,a),b);}
__device__ float clamp_f(float x,float a,float b){return fminf(fmaxf(x,a),b);}
__host__ __device__ int div_up(int x,int y){return (x+y-1)/y;}
int next_pow2(int x){int n=1;while(n<x)n*=2;return n;}
struct PyramidMeta { const uint8_t* smooth[8];int w[8];int h[8]; };
inline void compute_level_quotas(const int* w, const int* h, int num_levels,
                                 int max_keypoints, std::vector<int>& out_quotas) {
    out_quotas.assign(static_cast<size_t>(num_levels), 0);
    if (num_levels <= 0) return;

    double total_area = 0.0;
    for (int l = 0; l < num_levels; ++l) {
        total_area += static_cast<double>(w[l]) * h[l];
    }

    int assigned = 0;
    for (int l = 0; l < num_levels; ++l) {
        const double frac = (static_cast<double>(w[l]) * h[l]) / total_area;
        out_quotas[l] = std::max(10, static_cast<int>(std::round(max_keypoints * frac)));
        assigned += out_quotas[l];
    }
    out_quotas[0] += (max_keypoints - assigned);
}

// Deterministic 3x3 NMS check (strict '>' for upper-left neighbors, '>=' for lower-right)
__device__ __forceinline__ bool is_nms3x3_max(
    const float* __restrict__ score_map, int w, int x, int y, float& out_score) {
    const float* rm = score_map + (y - 1) * w;
    const float* r0 = score_map + y * w;
    const float* rp = score_map + (y + 1) * w;

    const float s = r0[x];
    out_score = s;
    if (s <= 0.0f) return false;

    return (s > rm[x - 1] && s > rm[x] && s > rm[x + 1] &&
            s > r0[x - 1] && s >= r0[x + 1] &&
            s >= rp[x - 1] && s >= rp[x] && s >= rp[x + 1]);
}

// Exact integer Intensity Centroid orientation over circular r = ORB_PATCH_RADIUS patch
__device__ __forceinline__ float compute_ic_angle(
    const uint8_t* __restrict__ smooth, int w, int cx, int cy) {
    const int r2 = ORB_PATCH_RADIUS * ORB_PATCH_RADIUS;
    int m10 = 0;
    int m01 = 0;
    for (int dy = -ORB_PATCH_RADIUS; dy <= ORB_PATCH_RADIUS; ++dy) {
        const uint8_t* row = smooth + (cy + dy) * w;
        const int max_dx = static_cast<int>(sqrtf(static_cast<float>(r2 - dy * dy)));
        for (int dx = -max_dx; dx <= max_dx; ++dx) {
            const int val = static_cast<int>(row[cx + dx]);
            m10 += dx * val;
            m01 += dy * val;
        }
    }
    return static_cast<float>(atan2(static_cast<double>(m01), static_cast<double>(m10)));
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool fast9(const uint8_t* p, int w, int threshold) {
    // Caller guarantees a 3-pixel margin. Midterm 3-of-4 heuristic, stricter than general FAST-9.
    
    const int high = *p + threshold, low = *p - threshold;
    const int a = p[-3*w], b = p[3], c = p[3*w], d = p[-3];
    if ((a > high) + (b > high) + (c > high) + (d > high) < 3 &&
        (a < low)  + (b < low)  + (c < low)  + (d < low)  < 3) return false;

    const int dx[] = {0,1,2,3,3,3,2,1,0,-1,-2,-3,-3,-3,-2,-1};
    const int dy[] = {-3,-3,-2,-1,0,1,2,3,3,3,2,1,0,-1,-2,-3};
    unsigned bright = 0, dark = 0;
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int i = 0; i < 16; ++i) {
        const int v = p[dy[i]*w + dx[i]];
        if (v > high) bright |= 1u << i;
        if (v < low) dark |= 1u << i;
    }
    // Duplicate the circle to include arcs crossing sample 15 -> 0.
    // Successive intersections find runs of length 2, 4, 8 and 9.
    bright |= bright << 16;
    dark |= dark << 16;
    bright &= bright >> 1; dark &= dark >> 1;
    bright &= bright >> 2; dark &= dark >> 2;
    bright &= bright >> 4; dark &= dark >> 4;
    return ((bright & (bright >> 1)) | (dark & (dark >> 1))) != 0;
}

}
__global__ void rgb_to_gray_v1(
    const uint8_t* __restrict__ rgb,
    uint8_t* __restrict__ gray,
    int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const int idx = y * w + x;
    const int base = idx * 3;
    int lum=(77*rgb[base]+150*rgb[base+1]+29*rgb[base+2]+128)>>8;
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

__device__ inline float harris_score_5x5_dev(const uint8_t* img, int w, int x, int y, float harris_k) {
    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        const uint8_t* r_prev = img + (y + dy - 1) * w;
        const uint8_t* r_curr = img + (y + dy) * w;
        const uint8_t* r_next = img + (y + dy + 1) * w;
        for (int dx = -2; dx <= 2; ++dx) {
            int xx = x + dx;
            // Explicit round-to-nearest ops: no FMA contraction, identical to the CPU V0 at any -fmad setting.
            const float ix = __fmul_rn(0.5f, __fsub_rn(static_cast<float>(r_curr[xx + 1]), static_cast<float>(r_curr[xx - 1])));
            const float iy = __fmul_rn(0.5f, __fsub_rn(static_cast<float>(r_next[xx]), static_cast<float>(r_prev[xx])));
            sxx = __fadd_rn(sxx, __fmul_rn(ix, ix));
            syy = __fadd_rn(syy, __fmul_rn(iy, iy));
            sxy = __fadd_rn(sxy, __fmul_rn(ix, iy));
        }
    }
    const float det = __fsub_rn(__fmul_rn(sxx, syy), __fmul_rn(sxy, sxy));
    const float tr = __fadd_rn(sxx, syy);
    return __fsub_rn(det, __fmul_rn(__fmul_rn(harris_k, tr), tr));
}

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
        const float r = harris_score_5x5_dev(raw, w, x, y, harris_k);
        if (r > 0.0f) score = r;
    }
    score_map[y * w + x] = score;
}

static constexpr int GRID_X = 8;
static constexpr int GRID_Y = 5;
static constexpr int NUM_CELLS = GRID_X * GRID_Y;

// Metadata per pyramid level for GPU-side 8x5 cell bucketing & Top-K selection
struct LevelSpecV3 {
    int w;
    int h;
    int quota;
    int key_offset;
    int cell_cap;
    float scale;
    const uint8_t* raw;
    const uint8_t* smooth;
};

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

// Textbook Batcher (1968) Bitonic Sort over a single block
__device__ void bitonic_sort_block(uint64_t* keys, int n) {
    if (n <= 1) return;
    int length = 1;
    while (length < n) length <<= 1;

    for (int i = n + threadIdx.x; i < length; i += blockDim.x) {
        keys[i] = ~static_cast<uint64_t>(0);
    }
    __syncthreads();

    for (int size = 2; size <= length; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < (length >> 1); i += blockDim.x) {
                const int a = 2 * i - (i & (stride - 1));
                const int b = a + stride;
                const uint64_t left = keys[a];
                const uint64_t right = keys[b];
                if ((left > right) == ((a & size) == 0)) {
                    keys[a] = right;
                    keys[b] = left;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void compute_level_offsets_v3(
    const LevelSpecV3* __restrict__ levels,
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

__global__ void bitonic_sort_cells_v3(
    const LevelSpecV3* __restrict__ levels,
    uint64_t* __restrict__ cell_keys,
    const int* __restrict__ cell_sizes) {
    const int gcell = blockIdx.x;
    const int l = gcell / NUM_CELLS;
    const int c = gcell % NUM_CELLS;
    const LevelSpecV3 lvl = levels[l];
    const int n = cell_sizes[gcell];
    if (n <= 1) return;
    bitonic_sort_block(
        cell_keys + static_cast<size_t>(lvl.key_offset) + static_cast<size_t>(c) * lvl.cell_cap,
        n);
}

__device__ __forceinline__ int count_before_sorted(
    const uint64_t* __restrict__ row, int begin, int end, uint64_t key) {
    int lo = begin;
    int hi = end;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (row[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo - begin;
}

// Parallel 40-way binary-search rank merge:
// Pass 0 ranks primary per-cell quotas; Pass 1 ranks overflow refill elements.
__global__ void parallel_rank_merge_v3(
    const LevelSpecV3* __restrict__ levels,
    const uint64_t* __restrict__ cell_keys,
    const int* __restrict__ cell_sizes,
    const int* __restrict__ level_offsets,
    uint64_t* __restrict__ selected) {
    const int l = blockIdx.x / NUM_CELLS;
    const int cell = blockIdx.x % NUM_CELLS;
    const LevelSpecV3 lvl = levels[l];
    const int limit = level_offsets[l + 1] - level_offsets[l];
    if (limit <= 0) return;

    const int per_cell = max(1, helper::div_up(lvl.quota, NUM_CELLS));
    const int* sizes = cell_sizes + l * NUM_CELLS;
    const uint64_t* lists = cell_keys + static_cast<size_t>(lvl.key_offset);

    __shared__ int s_ends[NUM_CELLS];
    __shared__ int s_first_count;

    if (threadIdx.x < NUM_CELLS) {
        s_ends[threadIdx.x] = min(sizes[threadIdx.x], per_cell);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int sum = 0;
        for (int c = 0; c < NUM_CELLS; ++c) sum += s_ends[c];
        s_first_count = sum;
    }
    __syncthreads();

    const int first_count = s_first_count;
    const int refill = max(0, limit - first_count);
    const int my_end = s_ends[cell];
    const int my_n = min(sizes[cell], my_end + refill);

    for (int i = threadIdx.x; i < my_n; i += blockDim.x) {
        const uint64_t key = lists[static_cast<size_t>(cell) * lvl.cell_cap + i];
        const bool is_overflow = (i >= my_end);
        int rank = is_overflow ? first_count : 0;
        for (int c = 0; c < NUM_CELLS && rank < limit; ++c) {
            const int begin = is_overflow ? s_ends[c] : 0;
            const int end = is_overflow ? min(sizes[c], begin + refill) : s_ends[c];
            rank += count_before_sorted(lists + static_cast<size_t>(c) * lvl.cell_cap, begin, end, key);
        }
        if (rank < limit) {
            selected[level_offsets[l] + rank] = key;
        }
    }
}

// Canonical per-level sort in shared memory -> exact (level asc, score desc, y asc, x asc)
__global__ void canonicalize_level_v3(
    uint64_t* __restrict__ selected,
    const int* __restrict__ level_offsets) {
    extern __shared__ uint64_t s_keys[];
    const int start = level_offsets[blockIdx.x];
    const int n = level_offsets[blockIdx.x + 1] - start;
    if (n <= 1) return;

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        s_keys[i] = selected[start + i];
    }
    bitonic_sort_block(s_keys, n);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        selected[start + i] = s_keys[i];
    }
}

// Exact integer Intensity Centroid orientation + SoA feature scatter
__global__ void ic_orientation_scatter_v3(
    const LevelSpecV3* __restrict__ levels,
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

    const LevelSpecV3 lvl = levels[l];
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

void build_level_specs(const int* w, const int* h, const float* scale,
                       uint8_t* const* d_raw, uint8_t* const* d_smooth,
                       int num_levels, const StitchConfig& cfg,
                       std::vector<LevelSpecV3>& out_specs,
                       size_t& out_total_key_slots) {
    out_specs.resize(static_cast<size_t>(num_levels));
    std::vector<int> quotas;
    helper::compute_level_quotas(w, h, num_levels, cfg.max_keypoints, quotas);

    size_t key_off = 0;
    for (int l = 0; l < num_levels; ++l) {
        LevelSpecV3& sp = out_specs[l];
        sp.w = w[l];
        sp.h = h[l];
        sp.scale = scale[l];
        sp.raw = d_raw[l];
        sp.smooth = d_smooth[l];
        sp.quota = quotas[l];

        // 3x3 NMS keeps at most 1 survivor per 2x2 block inside each 8x5 cell
        const int max_per_cell = helper::div_up(w[l], 16) * helper::div_up(h[l], 10);
        sp.cell_cap = std::max(64, helper::next_pow2(max_per_cell));
        sp.key_offset = static_cast<int>(key_off);
        key_off += static_cast<size_t>(NUM_CELLS) * static_cast<size_t>(sp.cell_cap);
    }
    out_total_key_slots = key_off;
}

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

            const uint8_t v1 = img[ry1 * w + rx1];
            const uint8_t v2 = img[ry2 * w + rx2];
            if (v1 < v2) {
                bits |= (1u << bit);
            }
        }
        dst[word] = bits;
    }
}


__constant__ int8_t cpat[1024];
__constant__ float ck[7];
__global__ void rbrief_const(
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
            const float p0 = static_cast<float>(cpat[p_off + 0]);
            const float p1 = static_cast<float>(cpat[p_off + 1]);
            const float p2 = static_cast<float>(cpat[p_off + 2]);
            const float p3 = static_cast<float>(cpat[p_off + 3]);

            int rx1 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p0)), __fmul_rn(sa, p1))));
            int ry1 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p0)), __fmul_rn(ca, p1))));
            int rx2 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p2)), __fmul_rn(sa, p3))));
            int ry2 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p2)), __fmul_rn(ca, p3))));

            rx1 = helper::clamp_i(rx1, 0, w - 1);
            ry1 = helper::clamp_i(ry1, 0, h - 1);
            rx2 = helper::clamp_i(rx2, 0, w - 1);
            ry2 = helper::clamp_i(ry2, 0, h - 1);

            const uint8_t v1 = img[ry1 * w + rx1];
            const uint8_t v2 = img[ry2 * w + rx2];
            if (v1 < v2) {
                bits |= (1u << bit);
            }
        }
        dst[word] = bits;
    }
}

__global__ void gaussian_blur_h_const(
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
        acc = __fadd_rn(acc, __fmul_rn(ck[t + GAUSSIAN_RADIUS], static_cast<float>(row[xx])));
    }
    tmp[y * w + x] = acc;
}

__global__ void gaussian_blur_v_const(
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
        acc = __fadd_rn(acc, __fmul_rn(ck[t + GAUSSIAN_RADIUS], tmp[yy * w + x]));
    }
    const int iv = static_cast<int>(__fadd_rn(acc, 0.5f));
    dst[y * w + x] = static_cast<uint8_t>(helper::clamp_i(iv, 0, 255));
}

// ============================================================================
// Version-specific kernels (V1 Top-K, V2 warp/keypoint, V3 compaction, V4 fused Stage 1)
// ============================================================================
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

// Everything one image needs on the GPU; allocated once per image size and reused.
struct Work {
    bool ready = false;
    int img_w = 0, img_h = 0;
    int w[L], h[L]; float scale[L];
    uint8_t *rgb = nullptr, *rgb_own = nullptr, *raw[L] = {}, *smooth[L] = {};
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

    void release() {
        void* ps[] = {rgb_own, tmp, score, weights, lx, ly, pat, keys, sel, counts, off, ncand, cand, lv};
        for (void* p : ps) if (p) cudaFree(p);
        for (int l = 0; l < L; ++l) { if (raw[l]) cudaFree(raw[l]); if (smooth[l]) cudaFree(smooth[l]); raw[l] = smooth[l] = nullptr; }
        rgb = rgb_own = nullptr; ready = false;
    }
};

// Same pyramid geometry as s123::build_pyramid (midterm V0).
static void pyramid_geometry(int W0, int H0, const StitchConfig& cfg, int* w, int* h, float* sc) {
    double inv = 1.0;
    w[0] = W0; h[0] = H0; sc[0] = 1.0f;
    for (int l = 1; l < L; ++l) {
        inv /= static_cast<double>(cfg.scale_factor);
        w[l] = std::max(64, static_cast<int>(std::round(W0 * inv)));
        h[l] = std::max(48, static_cast<int>(std::round(H0 * inv)));
        sc[l] = static_cast<float>(W0) / static_cast<float>(w[l]);
    }
}

static const float K7[7] = {.032946f, .097782f, .196550f, .245444f, .196550f, .097782f, .032946f};

static void setup_work(Work& W, int img_w, int img_h, const StitchConfig& cfg) {
    if (W.ready) W.release();
    W.img_w = img_w; W.img_h = img_h;
    pyramid_geometry(img_w, img_h, cfg, W.w, W.h, W.scale);
    for (int l = 0; l < L; ++l) {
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
    W.rgb_own = dalloc<uint8_t>(W.px0 * 3);
    W.tmp = dalloc<float>(W.px0); W.score = dalloc<float>(W.px0);
    W.weights = dalloc<float>(7); CK(cudaMemcpy(W.weights, K7, sizeof(K7), cudaMemcpyHostToDevice));
    int8_t pat[256][4]; get_brief_pattern_midterm(pat);
    W.pat = dalloc<int8_t>(1024); CK(cudaMemcpy(W.pat, &pat[0][0], 1024, cudaMemcpyHostToDevice));
    W.keys = dalloc<uint64_t>(total); W.sel = dalloc<uint64_t>(MAXK);
    W.counts = dalloc<int>(L * NUM_CELLS); W.off = dalloc<int>(L + 1); W.ncand = dalloc<int>(L);
    W.cand = dalloc<uint32_t>(W.px0);
    W.lx = dalloc<float>(MAXK); W.ly = dalloc<float>(MAXK);
    W.ready = true;
}

// ============================================================================
// One image through Stage 1-3 (shared by V1-V4; `o.version` selects the kernels)
// ============================================================================
// One image through Stage 1-3 on the GPU. Adds per-phase milliseconds into t[].
static void run_gpu(const Opt& o, Work& W, const ImageRGB& im, const StitchConfig& cfg, Events& ev,
                    double* t, int num_sms) {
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
    // Only the keypoint count goes back to the host; Stage 4 reads the features on the GPU.
    if (v != 1) CK(cudaMemcpy(&W.n, W.off + L, sizeof(int), cudaMemcpyDeviceToHost));
    ev.mark(P_D2H);
    ev.finish(t);
}

// ============================================================================
// Adapter to the shared pipeline: fills the caller's DeviceFeatures for Stage 4
// ============================================================================
struct Slot { const uint8_t* host = nullptr; Work W; };

static void run_front(int version, const ImageRGB& img, const StitchConfig& cfg_in, DeviceFeatures& out,
                      StageTimings& t, uint8_t* d_rgb_external) {
    free_device_features(out);
    out.width = img.width;
    out.height = img.height;
    if (img.empty()) return;
    const StitchConfig cfg = midterm_config(cfg_in);

    static Slot slots[2]; static int next_slot = 0; static Events* ev = nullptr; static int num_sms = 0;
    if (!ev) {
        ev = new Events();
        CK(cudaMemcpyToSymbol(ck, K7, sizeof(K7)));
        cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); num_sms = p.multiProcessorCount;
    }
    Slot* s = (slots[0].host == img.data.data()) ? &slots[0] : (slots[1].host == img.data.data()) ? &slots[1] : nullptr;
    if (!s) { s = &slots[next_slot]; next_slot ^= 1; s->host = img.data.data(); }
    if (!s->W.ready || s->W.img_w != img.width || s->W.img_h != img.height) setup_work(s->W, img.width, img.height, cfg);

    ::helper::alloc_device_features(out, MAXK);
    s->W.f = out;                                   // kernels write straight into the caller's arrays
    s->W.rgb = d_rgb_external ? d_rgb_external : s->W.rgb_own;

    Opt o; o.version = version; o.bx = 32; o.by = 4; o.wpb = 128; o.sort_t = 512;   // chosen on T4
    double ph[NPH] = {0};
    run_gpu(o, s->W, img, cfg, *ev, ph, num_sms);
    out.n = s->W.n;

    const double s1 = ph[P_GRAY] + ph[P_DOWN] + ph[P_BLURH] + ph[P_BLURV] + ph[P_FUSED];
    const double s2 = ph[P_DETECT] + ph[P_MEMSET] + ph[P_FASTA] + ph[P_HARRISB] + ph[P_NMS] + ph[P_TOPK] + ph[P_ORIENT];
    const double s3 = ph[P_DESC];
    t.stage1_preproc_ms += s1;
    t.stage2_detect_ms += s2;
    t.stage3_describe_ms += s3;
    t.total_kernel_ms += s1 + s2 + s3;
    t.h2d_transfer_ms += ph[P_H2D];
    t.d2h_transfer_ms += ph[P_D2H];
}

}  // namespace s123

// ============================================================================
// Registered front-ends: ./stitch --version N runs front VN + back VN
// ============================================================================
void front_v1(const ImageRGB& img, const StitchConfig& cfg, DeviceFeatures& out, cudaStream_t, StageTimings& t) {
    s123::run_front(1, img, cfg, out, t, nullptr);
}
void front_v2(const ImageRGB& img, const StitchConfig& cfg, DeviceFeatures& out, cudaStream_t, StageTimings& t) {
    s123::run_front(2, img, cfg, out, t, nullptr);
}
void front_v3(const ImageRGB& img, const StitchConfig& cfg, DeviceFeatures& out, cudaStream_t, StageTimings& t) {
    s123::run_front(3, img, cfg, out, t, nullptr);
}
// V4 uploads the RGB image into the V4 pipeline cache so back_v4 (Stage 6) reuses it without a second H2D.
void front_v4(const ImageRGB& img, const StitchConfig& cfg, DeviceFeatures& out, cudaStream_t, StageTimings& t) {
    v4::PipelineCacheV4& cache = v4::get_pipeline_cache();
    const uint8_t* hp = img.data.data();
    v4::FrontSlotV4* slot = (cache.front_slots[0].resident_host_ptr == hp) ? &cache.front_slots[0]
                          : (cache.front_slots[1].resident_host_ptr == hp) ? &cache.front_slots[1] : nullptr;
    if (!slot) { slot = &cache.front_slots[cache.next_slot & 1]; cache.next_slot = (cache.next_slot + 1) & 1; }
    slot->d_rgb.reserve(img.data.size());
    s123::run_front(4, img, cfg, out, t, slot->d_rgb.ptr);
    slot->resident_host_ptr = hp;
    slot->resident_w = img.width;
    slot->resident_h = img.height;
}

REGISTER_FRONT_VERSION(1, front_v1)
REGISTER_FRONT_VERSION(2, front_v2)
REGISTER_FRONT_VERSION(3, front_v3)
REGISTER_FRONT_VERSION(4, front_v4)
