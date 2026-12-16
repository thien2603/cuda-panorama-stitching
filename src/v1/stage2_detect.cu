/**
 * @file v1/stage2_detect.cu
 * @brief V1 Basic CUDA — Stage 2 (Keypoint Detection):
 *        Direct 1-thread-per-unit GPU parallelization of V0 Stage 2 using global memory only.
 *          - fast9_harris_v1   : 2D 16x16, verbatim OpenCV CUDA FAST-9 [R4] + Harris 5x5 [R5]
 *          - nms3x3_compact_v1 : 2D 16x16, 3x3 NMS + global atomicAdd compaction [R14]
 *          - 8x5 Grid-stratified Top-K + canonical sort (matches V0 deterministically)
 *          - ic_orientation_v1 : 1D 128, 1 thread/keypoint, r=15 Intensity Centroid [R6, R8]
 */

#include "internal.cuh"
#include "opencv_fast_cuda.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace v1 {
namespace {

using HostClock = std::chrono::high_resolution_clock;

inline double host_ms(HostClock::time_point t0, HostClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

__device__ __forceinline__ float harris_score_5x5_dev(
    const uint8_t* __restrict__ img, int w, int x, int y, float harris_k) {
    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        const uint8_t* r_prev = img + (y + dy - 1) * w;
        const uint8_t* r_curr = img + (y + dy) * w;
        const uint8_t* r_next = img + (y + dy + 1) * w;
        for (int dx = -2; dx <= 2; ++dx) {
            const int xx = x + dx;
            const float ix = 0.5f * (static_cast<float>(r_curr[xx + 1]) - static_cast<float>(r_curr[xx - 1]));
            const float iy = 0.5f * (static_cast<float>(r_next[xx]) - static_cast<float>(r_prev[xx]));
            sxx += ix * ix;
            syy += iy * iy;
            sxy += ix * iy;
        }
    }
    const float det = sxx * syy - sxy * sxy;
    const float tr = sxx + syy;
    return det - harris_k * tr * tr;
}

__global__ void fast9_harris_v1(
    const uint8_t* __restrict__ raw,
    float* __restrict__ score_map,
    int w, int h, int border, int fast_thresh, float harris_k) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float score = 0.0f;
    if (x >= border && x < w - border && y >= border && y < h - border) {
        if (opencv_fast9_is_corner_dev(raw, w, x, y, fast_thresh)) {
            const float r = harris_score_5x5_dev(raw, w, x, y, harris_k);
            if (r > 0.0f) score = r;
        }
    }
    score_map[y * w + x] = score;
}

__global__ void nms3x3_compact_v1(
    const float* __restrict__ score_map,
    int w, int h, int border,
    GpuCandidateV1* __restrict__ out_cands,
    int* __restrict__ out_count,
    int max_cands) {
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
        const int idx = atomicAdd(out_count, 1);
        if (idx < max_cands) {
            out_cands[idx].lx = static_cast<int16_t>(x);
            out_cands[idx].ly = static_cast<int16_t>(y);
            out_cands[idx].score = s;
        }
    }
}

__global__ void ic_orientation_v1(
    PyramidMetaV1 pyr,
    const float* __restrict__ kp_lx,
    const float* __restrict__ kp_ly,
    const int* __restrict__ kp_level,
    float* __restrict__ out_angle,
    int n_kps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_kps) return;

    const int lvl = kp_level[i];
    const uint8_t* smooth = pyr.smooth[lvl];
    const int w = pyr.w[lvl];
    const int cx = static_cast<int>(kp_lx[i]);
    const int cy = static_cast<int>(kp_ly[i]);

    const int r2 = ORB_PATCH_RADIUS * ORB_PATCH_RADIUS;
    float m10 = 0.0f;
    float m01 = 0.0f;
    for (int dy = -ORB_PATCH_RADIUS; dy <= ORB_PATCH_RADIUS; ++dy) {
        const uint8_t* row = smooth + (cy + dy) * w;
        const int max_dx = static_cast<int>(sqrtf(static_cast<float>(r2 - dy * dy)));
        for (int dx = -max_dx; dx <= max_dx; ++dx) {
            const float val = static_cast<float>(row[cx + dx]);
            m10 += static_cast<float>(dx) * val;
            m01 += static_cast<float>(dy) * val;
        }
    }
    out_angle[i] = atan2f(m01, m10);
}

}  // namespace

void launch_fast9_harris_v1(const uint8_t* d_raw, float* d_score_map,
                            int w, int h, int border, int fast_thresh,
                            float harris_k, cudaStream_t stream) {
    const dim3 block(16, 16);
    const dim3 grid((w + 15) / 16, (h + 15) / 16);
    fast9_harris_v1<<<grid, block, 0, stream>>>(
        d_raw, d_score_map, w, h, border, fast_thresh, harris_k);
    CUDA_CHECK(cudaGetLastError());
}

void run_stage2_detect(const StitchConfig& cfg, const PyramidGpuV1& pyr,
                       DeviceFeatures& out, float*& d_lx, float*& d_ly,
                       StageTimings& t) {
    d_lx = nullptr;
    d_ly = nullptr;
    const int L = pyr.num_levels;
    if (L <= 0) return;

    double total_area = 0.0;
    for (int l = 0; l < L; ++l) {
        total_area += static_cast<double>(pyr.w[l]) * pyr.h[l];
    }
    std::vector<int> level_quota(L, 0);
    int assigned = 0;
    for (int l = 0; l < L; ++l) {
        const double frac = (static_cast<double>(pyr.w[l]) * pyr.h[l]) / total_area;
        level_quota[l] = std::max(10, static_cast<int>(std::round(cfg.max_keypoints * frac)));
        assigned += level_quota[l];
    }
    level_quota[0] += (cfg.max_keypoints - assigned);

    const int border = cfg.border_margin;
    const int grid_x = 8;
    const int grid_y = 5;
    const int num_cells = grid_x * grid_y;
    const dim3 block(16, 16);

    const size_t l0_pixels = static_cast<size_t>(pyr.w[0]) * static_cast<size_t>(pyr.h[0]);
    const int max_cands = static_cast<int>(std::min<size_t>(l0_pixels, 250000u));

    float* d_score_map = nullptr;
    GpuCandidateV1* d_cands = nullptr;
    int* d_cand_count = nullptr;
    CUDA_CHECK(cudaMalloc(&d_score_map, l0_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cands, static_cast<size_t>(max_cands) * sizeof(GpuCandidateV1)));
    CUDA_CHECK(cudaMalloc(&d_cand_count, sizeof(int)));

    CudaTimer timer;
    double s2_kernel_ms = 0.0;
    double s2_host_topk_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;

    std::vector<GpuCandidateV1> h_cands;
    std::vector<std::vector<Keypoint>> cells(num_cells);
    std::vector<Keypoint> selected_kps;
    selected_kps.reserve(static_cast<size_t>(cfg.max_keypoints));

    auto by_score_desc = [](const Keypoint& a, const Keypoint& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.ly != b.ly) return a.ly < b.ly;
        return a.lx < b.lx;
    };

    for (int l = 0; l < L; ++l) {
        const int w = pyr.w[l];
        const int h = pyr.h[l];
        if (w <= 2 * border + 4 || h <= 2 * border + 4) continue;

        const int avail_w = w - 2 * border;
        const int avail_h = h - 2 * border;
        const dim3 grid_full((w + 15) / 16, (h + 15) / 16);
        const dim3 grid_inner((avail_w + 15) / 16, (avail_h + 15) / 16);

        CUDA_CHECK(cudaMemset(d_cand_count, 0, sizeof(int)));

        timer.start();
        fast9_harris_v1<<<grid_full, block>>>(
            pyr.d_raw[l], d_score_map, w, h, border, cfg.fast_threshold, cfg.harris_k);
        CUDA_CHECK(cudaGetLastError());

        nms3x3_compact_v1<<<grid_inner, block>>>(
            d_score_map, w, h, border, d_cands, d_cand_count, max_cands);
        CUDA_CHECK(cudaGetLastError());
        s2_kernel_ms += static_cast<double>(timer.stop());

        int h_count = 0;
        timer.start();
        CUDA_CHECK(cudaMemcpy(&h_count, d_cand_count, sizeof(int), cudaMemcpyDeviceToHost));
        if (h_count > max_cands) h_count = max_cands;
        if (h_count > 0) {
            h_cands.resize(static_cast<size_t>(h_count));
            CUDA_CHECK(cudaMemcpy(
                h_cands.data(), d_cands,
                static_cast<size_t>(h_count) * sizeof(GpuCandidateV1),
                cudaMemcpyDeviceToHost));
        }
        d2h_ms += static_cast<double>(timer.stop());

        if (h_count <= 0) continue;

        auto t_topk_s = HostClock::now();
        for (int c = 0; c < num_cells; ++c) cells[c].clear();

        for (int k = 0; k < h_count; ++k) {
            const int x = static_cast<int>(h_cands[k].lx);
            const int y = static_cast<int>(h_cands[k].ly);
            const int gx = std::min(grid_x - 1, ((x - border) * grid_x) / avail_w);
            const int gy = std::min(grid_y - 1, ((y - border) * grid_y) / avail_h);
            Keypoint kp;
            kp.lx = static_cast<float>(x);
            kp.ly = static_cast<float>(y);
            kp.x = kp.lx * pyr.scale[l];
            kp.y = kp.ly * pyr.scale[l];
            kp.score = h_cands[k].score;
            kp.level = l;
            cells[gy * grid_x + gx].push_back(kp);
        }

        const int quota = level_quota[l];
        const int per_cell = std::max(1, (quota + num_cells - 1) / num_cells);
        std::vector<Keypoint> level_kept;
        std::vector<Keypoint> overflow;
        level_kept.reserve(static_cast<size_t>(quota));

        for (int c = 0; c < num_cells; ++c) {
            auto& bucket = cells[c];
            if (bucket.empty()) continue;
            std::sort(bucket.begin(), bucket.end(), by_score_desc);
            const int take = std::min(per_cell, static_cast<int>(bucket.size()));
            for (int i = 0; i < take; ++i) level_kept.push_back(bucket[i]);
            for (size_t i = static_cast<size_t>(take); i < bucket.size(); ++i) overflow.push_back(bucket[i]);
        }

        if (static_cast<int>(level_kept.size()) > quota) {
            std::sort(level_kept.begin(), level_kept.end(), by_score_desc);
            level_kept.resize(static_cast<size_t>(quota));
        } else if (static_cast<int>(level_kept.size()) < quota && !overflow.empty()) {
            const int need = quota - static_cast<int>(level_kept.size());
            if (static_cast<int>(overflow.size()) > need) {
                std::partial_sort(overflow.begin(), overflow.begin() + need, overflow.end(), by_score_desc);
                overflow.resize(static_cast<size_t>(need));
            }
            level_kept.insert(level_kept.end(), overflow.begin(), overflow.end());
        }

        selected_kps.insert(selected_kps.end(), level_kept.begin(), level_kept.end());
        auto t_topk_e = HostClock::now();
        s2_host_topk_ms += host_ms(t_topk_s, t_topk_e);
    }

    CUDA_CHECK(cudaFree(d_score_map));
    CUDA_CHECK(cudaFree(d_cands));
    CUDA_CHECK(cudaFree(d_cand_count));

    auto t_sort_s = HostClock::now();
    std::sort(selected_kps.begin(), selected_kps.end(), [](const Keypoint& a, const Keypoint& b) {
        if (a.level != b.level) return a.level < b.level;
        if (a.score != b.score) return a.score > b.score;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
    auto t_sort_e = HostClock::now();
    s2_host_topk_ms += host_ms(t_sort_s, t_sort_e);

    const int n_kps = static_cast<int>(selected_kps.size());
    out.n = n_kps;

    if (n_kps > 0) {
        std::vector<float> hx(n_kps), hy(n_kps), hlx(n_kps), hly(n_kps), hscore(n_kps);
        std::vector<int> hlevel(n_kps);
        for (int i = 0; i < n_kps; ++i) {
            hx[i] = selected_kps[i].x;
            hy[i] = selected_kps[i].y;
            hlx[i] = selected_kps[i].lx;
            hly[i] = selected_kps[i].ly;
            hscore[i] = selected_kps[i].score;
            hlevel[i] = selected_kps[i].level;
        }

        CUDA_CHECK(cudaMalloc(&out.x,     static_cast<size_t>(n_kps) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&out.y,     static_cast<size_t>(n_kps) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&out.score, static_cast<size_t>(n_kps) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&out.angle, static_cast<size_t>(n_kps) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&out.level, static_cast<size_t>(n_kps) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&out.desc,  static_cast<size_t>(n_kps) * 8u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_lx,      static_cast<size_t>(n_kps) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ly,      static_cast<size_t>(n_kps) * sizeof(float)));

        timer.start();
        CUDA_CHECK(cudaMemcpy(out.x,     hx.data(),     static_cast<size_t>(n_kps) * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(out.y,     hy.data(),     static_cast<size_t>(n_kps) * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(out.score, hscore.data(), static_cast<size_t>(n_kps) * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(out.level, hlevel.data(), static_cast<size_t>(n_kps) * sizeof(int),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lx,      hlx.data(),    static_cast<size_t>(n_kps) * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ly,      hly.data(),    static_cast<size_t>(n_kps) * sizeof(float), cudaMemcpyHostToDevice));
        h2d_ms += static_cast<double>(timer.stop());

        const int block1d = 128;
        const int grid1d = (n_kps + block1d - 1) / block1d;
        timer.start();
        ic_orientation_v1<<<grid1d, block1d>>>(
            pyr.make_meta(), d_lx, d_ly, out.level, out.angle, n_kps);
        CUDA_CHECK(cudaGetLastError());
        s2_kernel_ms += static_cast<double>(timer.stop());
    }

    t.stage2_detect_ms += (s2_kernel_ms + s2_host_topk_ms);
    t.total_kernel_ms += s2_kernel_ms;
    t.h2d_transfer_ms += h2d_ms;
    t.d2h_transfer_ms += d2h_ms;
}

}  // namespace v1
