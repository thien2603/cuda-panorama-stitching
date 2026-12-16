/**
 * @file v2/stage4_match.cu
 * @brief V2 Stage 4 (CUDA Memory Hierarchy — Shared-Memory Descriptor Tiling [R14, R15]):
 *        Each 128-thread block cooperatively loads tiles of 128 256-bit descriptors from Image B
 *        into __shared__ memory (4 KB/block) and reuses them across all 128 threads in Image A,
 *        cutting global-memory reads of desc_b by 128x while preserving exact V0 match parity.
 */

#include "internal.cuh"

#include <algorithm>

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
    v1::GpuMatchV1* __restrict__ out_matches,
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
        v1::GpuMatchV1 m;
        m.idx_a = i;
        m.idx_b = best_j;
        m.dist = best_d;
        m.ax = xa[i];
        m.ay = ya[i];
        m.bx = xb[best_j];
        m.by = yb[best_j];
        out_matches[slot] = m;
    }
}

}  // namespace

void launch_stage4_on_device(const DeviceFeatures& fa, const DeviceFeatures& fb,
                             const StitchConfig& cfg,
                             v1::GpuMatchV1* d_matches, int* d_match_count,
                             cudaStream_t stream,
                             std::vector<v1::GpuMatchV1>& out_matches,
                             double& out_kernel_ms, double& out_d2h_ms) {
    out_matches.clear();
    out_kernel_ms = 0.0;
    out_d2h_ms = 0.0;
    if (fa.n <= 0 || fb.n < 2) return;

    CUDA_CHECK(cudaMemsetAsync(d_match_count, 0, sizeof(int), stream));

    CudaTimer timer;
    const int grid_s4 = (fa.n + TILE_B - 1) / TILE_B;
    timer.start(stream);
    bf_hamming_match_tiled_v2<<<grid_s4, TILE_B, 0, stream>>>(
        fa.desc, fa.x, fa.y, fa.n,
        fb.desc, fb.x, fb.y, fb.n,
        cfg.max_hamming_dist, cfg.ratio_threshold,
        d_matches, d_match_count);
    CUDA_CHECK(cudaGetLastError());
    out_kernel_ms = static_cast<double>(timer.stop(stream));

    int h_count = 0;
    timer.start(stream);
    CUDA_CHECK(cudaMemcpyAsync(&h_count, d_match_count, sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    out_d2h_ms += static_cast<double>(timer.stop(stream));

    if (h_count > 0) {
        out_matches.resize(static_cast<size_t>(h_count));
        timer.start(stream);
        CUDA_CHECK(cudaMemcpyAsync(
            out_matches.data(), d_matches,
            static_cast<size_t>(h_count) * sizeof(v1::GpuMatchV1),
            cudaMemcpyDeviceToHost, stream));
        out_d2h_ms += static_cast<double>(timer.stop(stream));
    }

    std::sort(out_matches.begin(), out_matches.end(),
              [](const v1::GpuMatchV1& a, const v1::GpuMatchV1& b) {
                  return a.idx_a < b.idx_a;
              });
}

void run_stage4_match(const DeviceFeatures& fa, const DeviceFeatures& fb,
                      const StitchConfig& cfg, std::vector<v1::GpuMatchV1>& out_matches,
                      StageTimings& t) {
    out_matches.clear();
    double s4_kernel_ms = 0.0, s4_d2h_ms = 0.0;

    if (fa.n > 0 && fb.n >= 2) {
        v1::GpuMatchV1* d_matches = nullptr;
        int* d_match_count = nullptr;
        CUDA_CHECK(cudaMalloc(&d_matches, static_cast<size_t>(fa.n) * sizeof(v1::GpuMatchV1)));
        CUDA_CHECK(cudaMalloc(&d_match_count, sizeof(int)));

        v2::launch_stage4_on_device(fa, fb, cfg, d_matches, d_match_count, nullptr,
                                    out_matches, s4_kernel_ms, s4_d2h_ms);

        CUDA_CHECK(cudaFree(d_matches));
        CUDA_CHECK(cudaFree(d_match_count));
    }

    t.stage4_match_ms = s4_kernel_ms;
    t.total_kernel_ms += s4_kernel_ms;
    t.d2h_transfer_ms += s4_d2h_ms;
}

}  // namespace v2
