/**
 * @file v2/stage2_detect.cu
 * @brief V2 Stage 2: Parallel Top-K (Bitonic Sort + 40-way binary-search rank merge,
 *        512 threads/cell) and warp-per-keypoint Intensity Centroid orientation (__shfl_down_sync).
 */

#include "internal.cuh"

namespace v2 {

using helper::NUM_CELLS;
using helper::LevelSpec;
using helper::div_up;

static constexpr unsigned FULL_MASK = 0xffffffffu;
static constexpr int SORT_THREADS = 512;
static constexpr int WARP_BLOCK = 128;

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

__global__ void bitonic_sort_cells_v3(
    const LevelSpec* __restrict__ levels,
    uint64_t* __restrict__ cell_keys,
    const int* __restrict__ cell_sizes) {
    const int gcell = blockIdx.x;
    const int l = gcell / NUM_CELLS;
    const int c = gcell % NUM_CELLS;
    const LevelSpec lvl = levels[l];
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

// Parallel 40-way binary-search rank merge (primary quotas + overflow refill)
__global__ void parallel_rank_merge_v3(
    const LevelSpec* __restrict__ levels,
    const uint64_t* __restrict__ cell_keys,
    const int* __restrict__ cell_sizes,
    const int* __restrict__ level_offsets,
    uint64_t* __restrict__ selected) {
    const int l = blockIdx.x / NUM_CELLS;
    const int cell = blockIdx.x % NUM_CELLS;
    const LevelSpec lvl = levels[l];
    const int limit = level_offsets[l + 1] - level_offsets[l];
    if (limit <= 0) return;

    const int per_cell = max(1, div_up(lvl.quota, NUM_CELLS));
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

// One warp per keypoint Intensity Centroid orientation (exact integer warp reduction)
__global__ void ic_orientation_warp_v2(
    const LevelSpec* __restrict__ levels,
    const uint64_t* __restrict__ selected,
    const int* __restrict__ level_offsets,
    int num_levels,
    DeviceFeatures out,
    float* __restrict__ out_lx,
    float* __restrict__ out_ly) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (i >= level_offsets[num_levels]) return;

    int l = 0;
    while (l < num_levels - 1 && i >= level_offsets[l + 1]) ++l;
    const LevelSpec lvl = levels[l];
    const uint64_t key = selected[i];
    const uint32_t pos = static_cast<uint32_t>(key & 0xffffffffull);
    const int x = static_cast<int>(pos % static_cast<uint32_t>(lvl.w));
    const int y = static_cast<int>(pos / static_cast<uint32_t>(lvl.w));

    const int dx = lane - ORB_PATCH_RADIUS;
    int m10 = 0, m01 = 0;
    for (int dy = -ORB_PATCH_RADIUS; dy <= ORB_PATCH_RADIUS; ++dy) {
        const int max_dx = static_cast<int>(sqrtf(static_cast<float>(
            ORB_PATCH_RADIUS * ORB_PATCH_RADIUS - dy * dy)));
        if (lane < 31 && abs(dx) <= max_dx) {
            const int v = lvl.smooth[(y + dy) * lvl.w + x + dx];
            m10 += dx * v;
            m01 += dy * v;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        m10 += __shfl_down_sync(FULL_MASK, m10, o);
        m01 += __shfl_down_sync(FULL_MASK, m01, o);
    }
    if (lane == 0) {
        out_lx[i] = static_cast<float>(x);
        out_ly[i] = static_cast<float>(y);
        out.x[i] = static_cast<float>(x) * lvl.scale;
        out.y[i] = static_cast<float>(y) * lvl.scale;
        out.score[i] = __uint_as_float(~static_cast<uint32_t>(key >> 32));
        out.level[i] = l;
        out.angle[i] = static_cast<float>(atan2(static_cast<double>(m01), static_cast<double>(m10)));
    }
}

void launch_stage2_topk_orient(helper::FrontWork& W, const StitchConfig& cfg,
                               helper::PhaseEvents& ev) {
    const int L = W.num_levels;
    v1::launch_stage2_offsets(W);
    const size_t smem = static_cast<size_t>(8 * helper::next_pow2(W.quota0));
    bitonic_sort_cells_v3<<<L * NUM_CELLS, SORT_THREADS>>>(W.lv, W.keys, W.counts);
    parallel_rank_merge_v3<<<L * NUM_CELLS, SORT_THREADS>>>(W.lv, W.keys, W.counts, W.off, W.sel);
    canonicalize_level_v3<<<L, SORT_THREADS, smem>>>(W.sel, W.off);
    ev.mark(helper::PH_TOPK);

    ic_orientation_warp_v2<<<div_up(cfg.max_keypoints * 32, WARP_BLOCK), WARP_BLOCK>>>(
        W.lv, W.sel, W.off, L, W.f, W.lx, W.ly);
    ev.mark(helper::PH_ORIENT);
}

}  // namespace v2
