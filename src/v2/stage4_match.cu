/**
 * @file v2/stage4_match.cu
 * @brief V2 Stage 4 (CUDA Memory Hierarchy — Shared-Memory Descriptor Tiling):
 *        Each 128-thread block cooperatively loads tiles of 128 256-bit descriptors from Image B
 *        into __shared__ memory (4 KB/block) and reuses them across all 128 threads in Image A,
 *        cutting global-memory reads of desc_b by 128x while preserving exact V0 match parity.
 */

#include "internal.cuh"

namespace v2 {
namespace {

constexpr int TILE_B = 128;

__global__ void bf_hamming_match_tiled_v2(
    const uint32_t* __restrict__ desc_a,
    const float* __restrict__ xa,
    const float* __restrict__ ya,
    int na,
    const uint32_t* __restrict__ desc_b,
    const float* __restrict__ xb,
    const float* __restrict__ yb,
    int nb,
    int max_hamming_dist,
    float ratio_threshold,
    helper::GpuMatch* __restrict__ out_matches,
    int* __restrict__ out_count) {
    __shared__ uint32_t s_desc_b[TILE_B][8];

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = (i < na);

    uint32_t da[8];
    if (active) {
        const size_t base_a = static_cast<size_t>(i) * 8u;
        for (int w = 0; w < 8; ++w) {
            da[w] = desc_a[base_a + static_cast<size_t>(w)];
        }
    }

    int best_d = 257;
    int second_d = 257;
    int best_j = -1;

    for (int tile_start = 0; tile_start < nb; tile_start += TILE_B) {
        const int j_load = tile_start + threadIdx.x;
        if (j_load < nb) {
            const size_t base_b = static_cast<size_t>(j_load) * 8u;
            for (int w = 0; w < 8; ++w) {
                s_desc_b[threadIdx.x][w] = desc_b[base_b + static_cast<size_t>(w)];
            }
        }
        __syncthreads();

        if (active) {
            const int tile_len = (nb - tile_start < TILE_B) ? (nb - tile_start) : TILE_B;
            for (int k = 0; k < tile_len; ++k) {
                int d = 0;
                for (int w = 0; w < 8; ++w) {
                    d += __popc(da[w] ^ s_desc_b[k][w]);
                }
                const int j = tile_start + k;
                if (d < best_d) {
                    second_d = best_d;
                    best_d = d;
                    best_j = j;
                } else if (d < second_d) {
                    second_d = d;
                }
            }
        }
        __syncthreads();
    }

    if (active && best_j >= 0 &&
        best_d <= max_hamming_dist &&
        static_cast<float>(best_d) < ratio_threshold * static_cast<float>(second_d)) {
        const int slot = atomicAdd(out_count, 1);
        out_matches[slot] = {i, best_j, best_d, xa[i], ya[i], xb[best_j], yb[best_j]};
    }
}

}  // namespace

void launch_stage4_on_device(const DeviceFeatures& fa, const DeviceFeatures& fb,
                             const StitchConfig& cfg,
                             helper::GpuMatch* d_matches, int* d_match_count,
                             cudaStream_t stream,
                             std::vector<helper::GpuMatch>& out_matches,
                             double& out_kernel_ms, double& out_d2h_ms) {
    out_matches.clear();
    out_kernel_ms = 0.0;
    out_d2h_ms = 0.0;
    if (fa.n <= 0 || fb.n < 2) return;

    CUDA_CHECK(cudaMemsetAsync(d_match_count, 0, sizeof(int), stream));

    CudaTimer timer;
    const int grid_s4 = helper::div_up(fa.n, TILE_B);
    timer.start(stream);
    bf_hamming_match_tiled_v2<<<grid_s4, TILE_B, 0, stream>>>(
        fa.desc, fa.x, fa.y, fa.n,
        fb.desc, fb.x, fb.y, fb.n,
        cfg.max_hamming_dist, cfg.ratio_threshold,
        d_matches, d_match_count);
    CUDA_CHECK(cudaGetLastError());
    out_kernel_ms = static_cast<double>(timer.stop(stream));

    helper::download_and_sort_matches(d_matches, d_match_count, stream, out_matches, out_d2h_ms);
}

void run_stage4_match(const DeviceFeatures& fa, const DeviceFeatures& fb,
                      const StitchConfig& cfg, std::vector<helper::GpuMatch>& out_matches,
                      StageTimings& t) {
    helper::run_match_with_temp_buffers(fa, fb, cfg, out_matches, t, v2::launch_stage4_on_device);
}

}  // namespace v2
