/**
 * @file helper/match_common.cuh
 * @brief Shared Stage 4 Feature Matching data structures and host D2H/sorting/unpacking
 *        helpers used across V1-V4.
 */

#ifndef STITCH_HELPER_MATCH_COMMON_CUH
#define STITCH_HELPER_MATCH_COMMON_CUH

#include "common.h"
#include "cuda_utils.cuh"
#include "versions.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <vector>

namespace helper {

// Compact match record carrying coordinates directly from GPU DeviceFeatures
struct GpuMatch {
    int idx_a;
    int idx_b;
    int dist;
    float ax;
    float ay;
    float bx;
    float by;
};

// Download GPU match buffer + count D2H and sort ascending by idx_a for V0 determinism
inline void download_and_sort_matches(const GpuMatch* d_matches,
                                      const int* d_match_count,
                                      cudaStream_t stream,
                                      std::vector<GpuMatch>& out_matches,
                                      double& out_d2h_ms) {
    out_matches.clear();
    CudaTimer timer;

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
            static_cast<size_t>(h_count) * sizeof(GpuMatch),
            cudaMemcpyDeviceToHost, stream));
        out_d2h_ms += static_cast<double>(timer.stop(stream));
    }

    std::sort(out_matches.begin(), out_matches.end(),
              [](const GpuMatch& a, const GpuMatch& b) {
                  return a.idx_a < b.idx_a;
              });
}

// Allocate temporary GPU match buffers, invoke version-specific launcher, and record timings
template <typename LauncherFn>
inline void run_match_with_temp_buffers(const DeviceFeatures& fa,
                                        const DeviceFeatures& fb,
                                        const StitchConfig& cfg,
                                        std::vector<GpuMatch>& out_matches,
                                        StageTimings& t,
                                        LauncherFn&& launch_fn) {
    out_matches.clear();
    double s4_kernel_ms = 0.0;
    double s4_d2h_ms = 0.0;

    if (fa.n > 0 && fb.n >= 2) {
        GpuMatch* d_matches = nullptr;
        int* d_match_count = nullptr;
        CUDA_CHECK(cudaMalloc(&d_matches, static_cast<size_t>(fa.n) * sizeof(GpuMatch)));
        CUDA_CHECK(cudaMalloc(&d_match_count, sizeof(int)));

        launch_fn(fa, fb, cfg, d_matches, d_match_count, nullptr,
                  out_matches, s4_kernel_ms, s4_d2h_ms);

        CUDA_CHECK(cudaFree(d_matches));
        CUDA_CHECK(cudaFree(d_match_count));
    }

    t.stage4_match_ms = s4_kernel_ms;
    t.total_kernel_ms += s4_kernel_ms;
    t.d2h_transfer_ms += s4_d2h_ms;
}

// Unpack AoS GpuMatch records into SoA coordinate vectors for Stage 5 RANSAC
inline void unpack_matches_to_coords(const std::vector<GpuMatch>& matches,
                                     std::vector<float>& ax, std::vector<float>& ay,
                                     std::vector<float>& bx, std::vector<float>& by) {
    const size_t n = matches.size();
    ax.resize(n);
    ay.resize(n);
    bx.resize(n);
    by.resize(n);
    for (size_t i = 0; i < n; ++i) {
        ax[i] = matches[i].ax;
        ay[i] = matches[i].ay;
        bx[i] = matches[i].bx;
        by[i] = matches[i].by;
    }
}

}  // namespace helper

#endif  // STITCH_HELPER_MATCH_COMMON_CUH
