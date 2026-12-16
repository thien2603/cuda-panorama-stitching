/**
 * @file v3/stage2_detect.cu
 * @brief V3 Stage 2 (Algorithmic Parallelism — 100% On-GPU Grid Top-K Selection):
 *        Eliminates V1/V2's D2H candidate transfer, CPU 8x5 Top-K sort, and H2D keypoint upload.
 *        - fast9_harris_v3       : Verbatim OpenCV CUDA FAST-9 [R4] + 5x5 Harris [R5]
 *        - nms_bin_cells_v3      : 3x3 NMS packing 64-bit key (~float_as_uint(score)<<32 | pos)
 *                                  directly into 40 spatial cells (8x5) with bounds guard
 *        - bitonic_sort_cells_v3 : Batcher Bitonic Sort [R18] per cell (1 block / cell)
 *        - parallel_rank_merge_v3: Binary-search parallel 40-way rank merge (adapted from
 *                                  Tran Danh Thien's front_v1_v3.cu)
 *        - canonicalize_level_v3 : Shared-memory bitonic canonical sort per pyramid level
 *        - ic_orientation_v3     : Exact integer Intensity Centroid moments [R6, R8]
 */

#include "internal.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace v3 {
namespace {

constexpr int SORT_THREADS = 256;

inline int next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

// 3x3 NMS directly binning into 8x5 cells with 64-bit deterministic sortable key:
// Upper 32 bits: ~__float_as_uint(score) (descending positive float -> ascending uint32)
// Lower 32 bits: y * w + x (row-major tie-break identical to V0)
__global__ void nms_bin_cells_v3(
    const float* __restrict__ score_map,
    int w, int h, int border,
    uint64_t* __restrict__ cell_keys,
    int* __restrict__ cell_sizes,
    int cell_cap) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x + border;
    const int y = blockIdx.y * blockDim.y + threadIdx.y + border;
    if (x >= w - border || y >= h - border) return;

    const float* rm = score_map + (y - 1) * w;
    const float* r0 = score_map + y * w;
    const float* rp = score_map + (y + 1) * w;

    const float s = r0[x];
    if (s <= 0.0f) return;

    if (s > rm[x - 1] && s > rm[x] && s > rm[x + 1] &&
        s > r0[x - 1] && s >= r0[x + 1] &&
        s >= rp[x - 1] && s >= rp[x] && s >= rp[x + 1]) {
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
}

// Textbook Batcher (1968) Bitonic Sort over a single block [R18]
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

// Parallel 40-way binary-search rank merge (adapted from front_v1_v3.cu)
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

    const int per_cell = max(1, (lvl.quota + NUM_CELLS - 1) / NUM_CELLS);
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

// Exact integer Intensity Centroid orientation [R6, R8] + SoA feature scatter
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

    const uint8_t* smooth = lvl.smooth;
    const int r2 = ORB_PATCH_RADIUS * ORB_PATCH_RADIUS;
    int m10 = 0;
    int m01 = 0;
    for (int dy = -ORB_PATCH_RADIUS; dy <= ORB_PATCH_RADIUS; ++dy) {
        const uint8_t* row = smooth + (y + dy) * lvl.w;
        const int max_dx = static_cast<int>(sqrtf(static_cast<float>(r2 - dy * dy)));
        for (int dx = -max_dx; dx <= max_dx; ++dx) {
            const int val = static_cast<int>(row[x + dx]);
            m10 += dx * val;
            m01 += dy * val;
        }
    }

    out_lx[i] = static_cast<float>(x);
    out_ly[i] = static_cast<float>(y);
    out.x[i] = static_cast<float>(x) * lvl.scale;
    out.y[i] = static_cast<float>(y) * lvl.scale;
    out.score[i] = __uint_as_float(~static_cast<uint32_t>(key >> 32));
    out.level[i] = l;
    out.angle[i] = static_cast<float>(atan2(static_cast<double>(m01), static_cast<double>(m10)));
}

}  // namespace

void build_level_specs(const int* w, const int* h, const float* scale,
                       uint8_t* const* d_raw, uint8_t* const* d_smooth,
                       int num_levels, const StitchConfig& cfg,
                       std::vector<LevelSpecV3>& out_specs,
                       size_t& out_total_key_slots) {
    out_specs.resize(static_cast<size_t>(num_levels));
    double total_area = 0.0;
    for (int l = 0; l < num_levels; ++l) {
        total_area += static_cast<double>(w[l]) * h[l];
    }

    int assigned = 0;
    size_t key_off = 0;
    for (int l = 0; l < num_levels; ++l) {
        LevelSpecV3& sp = out_specs[l];
        sp.w = w[l];
        sp.h = h[l];
        sp.scale = scale[l];
        sp.raw = d_raw[l];
        sp.smooth = d_smooth[l];
        const double frac = (static_cast<double>(w[l]) * h[l]) / total_area;
        sp.quota = std::max(10, static_cast<int>(std::round(cfg.max_keypoints * frac)));
        assigned += sp.quota;

        // 3x3 NMS keeps at most 1 survivor per 2x2 block inside each 8x5 cell
        const int max_per_cell = ((w[l] + 15) / 16) * ((h[l] + 9) / 10);
        sp.cell_cap = std::max(64, next_pow2(max_per_cell));
        sp.key_offset = static_cast<int>(key_off);
        key_off += static_cast<size_t>(NUM_CELLS) * static_cast<size_t>(sp.cell_cap);
    }
    if (num_levels > 0) {
        out_specs[0].quota += (cfg.max_keypoints - assigned);
    }
    out_total_key_slots = key_off;
}

void launch_stage2_on_device(
    const StitchConfig& cfg,
    const std::vector<LevelSpecV3>& h_levels,
    LevelSpecV3* d_levels,
    float* d_score_map,
    uint64_t* d_cell_keys,
    int* d_cell_sizes,
    int* d_level_offsets,
    uint64_t* d_selected,
    DeviceFeatures& out,
    float* d_lx,
    float* d_ly,
    cudaStream_t stream,
    double& out_kernel_ms,
    double& out_h2d_ms,
    double& out_d2h_ms) {
    out_kernel_ms = 0.0;
    out_h2d_ms = 0.0;
    out_d2h_ms = 0.0;

    const int L = static_cast<int>(h_levels.size());
    if (L <= 0) {
        out.n = 0;
        return;
    }

    int max_quota = 0;
    for (int l = 0; l < L; ++l) max_quota = std::max(max_quota, h_levels[l].quota);

    CudaTimer timer;
    timer.start(stream);
    CUDA_CHECK(cudaMemcpyAsync(d_levels, h_levels.data(),
                               static_cast<size_t>(L) * sizeof(LevelSpecV3),
                               cudaMemcpyHostToDevice, stream));
    out_h2d_ms = static_cast<double>(timer.stop(stream));

    const int border = cfg.border_margin;
    const dim3 block2d(16, 16);

    timer.start(stream);
    CUDA_CHECK(cudaMemsetAsync(d_cell_sizes, 0,
                               static_cast<size_t>(L) * NUM_CELLS * sizeof(int), stream));

    for (int l = 0; l < L; ++l) {
        const int w = h_levels[l].w;
        const int h = h_levels[l].h;
        if (w <= 2 * border + 4 || h <= 2 * border + 4) continue;

        const int avail_w = w - 2 * border;
        const int avail_h = h - 2 * border;
        const dim3 grid_inner((avail_w + 15) / 16, (avail_h + 15) / 16);

        v1::launch_fast9_harris_v1(
            h_levels[l].raw, d_score_map, w, h, border, cfg.fast_threshold, cfg.harris_k, stream);

        nms_bin_cells_v3<<<grid_inner, block2d, 0, stream>>>(
            d_score_map, w, h, border,
            d_cell_keys + static_cast<size_t>(h_levels[l].key_offset),
            d_cell_sizes + l * NUM_CELLS,
            h_levels[l].cell_cap);
        CUDA_CHECK(cudaGetLastError());
    }

    compute_level_offsets_v3<<<1, 1, 0, stream>>>(d_levels, L, d_cell_sizes, d_level_offsets);
    CUDA_CHECK(cudaGetLastError());

    bitonic_sort_cells_v3<<<L * NUM_CELLS, SORT_THREADS, 0, stream>>>(
        d_levels, d_cell_keys, d_cell_sizes);
    CUDA_CHECK(cudaGetLastError());

    parallel_rank_merge_v3<<<L * NUM_CELLS, 128, 0, stream>>>(
        d_levels, d_cell_keys, d_cell_sizes, d_level_offsets, d_selected);
    CUDA_CHECK(cudaGetLastError());

    const size_t canon_smem = static_cast<size_t>(next_pow2(std::max(1, max_quota))) * sizeof(uint64_t);
    canonicalize_level_v3<<<L, SORT_THREADS, canon_smem, stream>>>(d_selected, d_level_offsets);
    CUDA_CHECK(cudaGetLastError());

    const dim3 orient_grid((max_quota + 127) / 128, L);
    ic_orientation_scatter_v3<<<orient_grid, 128, 0, stream>>>(
        d_levels, d_selected, d_level_offsets, out, d_lx, d_ly);
    CUDA_CHECK(cudaGetLastError());
    out_kernel_ms = static_cast<double>(timer.stop(stream));

    // Transfer only 1 int (4 bytes) D2H to learn total selected keypoint count
    int h_total = 0;
    timer.start(stream);
    CUDA_CHECK(cudaMemcpyAsync(&h_total, d_level_offsets + L, sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    out_d2h_ms = static_cast<double>(timer.stop(stream));
    out.n = h_total;
}

void run_stage2_detect(const StitchConfig& cfg, const v1::PyramidGpuV1& pyr,
                       DeviceFeatures& out, float*& d_lx, float*& d_ly,
                       StageTimings& t) {
    d_lx = nullptr;
    d_ly = nullptr;
    const int L = pyr.num_levels;
    if (L <= 0) return;

    std::vector<LevelSpecV3> h_levels;
    size_t total_key_slots = 0;
    build_level_specs(pyr.w, pyr.h, pyr.scale, pyr.d_raw, pyr.d_smooth,
                      L, cfg, h_levels, total_key_slots);

    const size_t l0_pixels = static_cast<size_t>(pyr.w[0]) * static_cast<size_t>(pyr.h[0]);
    const size_t cap_kps = static_cast<size_t>(std::max(1, cfg.max_keypoints));

    // Allocate DeviceFeatures + level-local coords sized to max_keypoints (exact count read back as 1 int)
    CUDA_CHECK(cudaMalloc(&out.x,     cap_kps * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.y,     cap_kps * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.score, cap_kps * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.angle, cap_kps * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.level, cap_kps * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&out.desc,  cap_kps * 8u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_lx,      cap_kps * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ly,      cap_kps * sizeof(float)));

    // Pack all 6 Stage-2 temporary arrays into 1 single 256B-aligned scratch allocation
    // to prevent WDDM cudaMalloc latency from masking the on-GPU Top-K kernel speedup
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    const size_t off_levels   = 0u;
    const size_t off_score    = off_levels   + align256(static_cast<size_t>(L) * sizeof(LevelSpecV3));
    const size_t off_keys     = off_score    + align256(l0_pixels * sizeof(float));
    const size_t off_sizes    = off_keys     + align256(total_key_slots * sizeof(uint64_t));
    const size_t off_offsets  = off_sizes    + align256(static_cast<size_t>(L) * NUM_CELLS * sizeof(int));
    const size_t off_selected = off_offsets  + align256(static_cast<size_t>(L + 1) * sizeof(int));
    const size_t total_scratch = off_selected + align256(cap_kps * sizeof(uint64_t));

    uint8_t* d_scratch = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scratch, total_scratch));

    auto* d_levels        = reinterpret_cast<LevelSpecV3*>(d_scratch + off_levels);
    auto* d_score_map     = reinterpret_cast<float*>(d_scratch + off_score);
    auto* d_cell_keys     = reinterpret_cast<uint64_t*>(d_scratch + off_keys);
    auto* d_cell_sizes    = reinterpret_cast<int*>(d_scratch + off_sizes);
    auto* d_level_offsets = reinterpret_cast<int*>(d_scratch + off_offsets);
    auto* d_selected      = reinterpret_cast<uint64_t*>(d_scratch + off_selected);

    double s2_kernel_ms = 0.0, s2_h2d_ms = 0.0, s2_d2h_ms = 0.0;
    launch_stage2_on_device(
        cfg, h_levels, d_levels, d_score_map, d_cell_keys, d_cell_sizes,
        d_level_offsets, d_selected, out, d_lx, d_ly, nullptr,
        s2_kernel_ms, s2_h2d_ms, s2_d2h_ms);

    CUDA_CHECK(cudaFree(d_scratch));

    t.stage2_detect_ms += s2_kernel_ms;
    t.total_kernel_ms += s2_kernel_ms;
    t.h2d_transfer_ms += s2_h2d_ms;
    t.d2h_transfer_ms += s2_d2h_ms;
}

}  // namespace v3
