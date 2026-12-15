/**
 * @file front_v1.cu
 * @brief V1 Basic CUDA Front-end (Stages 1-3): straightforward, general-purpose GPU
 *        kernels with zero dataset-specific tuning, full V0 algorithmic parity,
 *        coalesced global-memory access, single H2D image upload, GPU-resident
 *        pyramid/feature buffers, and balanced core workload partitioning.
 *
 *   Stage 1 (Preprocessing):
 *     - rgb_to_gray_v1         : 2D 16x16 block, 1 thread/pixel, ITU-R BT.601 [R1, R14]
 *     - gaussian_blur_h_v1     : 2D 16x16 block, 1 thread/pixel, 7-tap separable H [R3, R15]
 *     - gaussian_blur_v_v1     : 2D 16x16 block, 1 thread/pixel, 7-tap separable V [R3, R15]
 *     - downsample_bilinear_v1 : 2D 16x16 block, 1 thread/pixel, half-pixel bilinear [R2, R3]
 *   Stage 2 (Keypoint Detection):
 *     - fast9_harris_v1        : 2D 16x16 block, 1 thread/pixel, FAST-9 + Harris 5x5 [R4, R5, R8]
 *     - nms3x3_compact_v1      : 2D 16x16 block, 1 thread/pixel, 3x3 NMS + atomicAdd [R8, R14]
 *     - Grid-stratified 8x5 Top-K + canonical deterministic sort (D4) on compact list
 *     - ic_orientation_v1      : 1D 128-thread block, 1 thread/keypoint, r=15 IC angle [R6, R8]
 *   Stage 3 (Descriptor Extraction):
 *     - rbrief_describe_v1     : 1D 128-thread block, 1 thread/keypoint, 256-bit rBRIEF [R7, R8, R17]
 *
 * Authors: Group 12 — Tran Danh Thien (23127120)
 * Verified references: see `references.md` ([R1]-[R8], [R14]-[R15], [R17]).
 */

#include "common.h"
#include "cuda_utils.cuh"
#include "versions.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using HostClock = std::chrono::high_resolution_clock;

inline double host_ms(HostClock::time_point t0, HostClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static constexpr int MAX_PYR_LEVELS = 16;

// Compact 8-byte NMS candidate transferred D2H for deterministic 8x5 Top-K selection [R14]
struct GpuCandidateV1 {
    int16_t lx;
    int16_t ly;
    float score;
};

// Small pass-by-value pyramid descriptor so Stage 2 orientation & Stage 3 rBRIEF
// launch ONE balanced 1D grid across all keypoints from all levels [R14]
struct PyramidMetaV1 {
    const uint8_t* smooth[MAX_PYR_LEVELS];
    int w[MAX_PYR_LEVELS];
    int h[MAX_PYR_LEVELS];
};

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ float clamp_f(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// ============================================================================
// Stage 1 Kernels: BT.601 Grayscale, Separable 7x7 Gaussian, Bilinear Pyramid
// References: [R1], [R2], [R3], [R14], [R15]
// Mapping: 2D grid, 16x16 threads/block (256 threads = 8 warps), 1 thread = 1 pixel
// ============================================================================

__global__ void rgb_to_gray_v1(
    const uint8_t* __restrict__ rgb,
    uint8_t* __restrict__ gray,
    int w,
    int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const int idx = y * w + x;
    const int base = idx * 3;
    const float r = static_cast<float>(rgb[base + 0]);
    const float g = static_cast<float>(rgb[base + 1]);
    const float b = static_cast<float>(rgb[base + 2]);
    // ITU-R BT.601 luma formula [R1]: Y = 0.299 R + 0.587 G + 0.114 B
    const int lum = static_cast<int>(0.299f * r + 0.587f * g + 0.114f * b + 0.5f);
    gray[idx] = static_cast<uint8_t>(clamp_i(lum, 0, 255));
}

__global__ void gaussian_blur_h_v1(
    const uint8_t* __restrict__ src,
    float* __restrict__ tmp,
    const float* __restrict__ k7,
    int w,
    int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const uint8_t* row = src + y * w;
    float acc = 0.0f;
    #pragma unroll
    for (int t = -3; t <= 3; ++t) {
        const int xx = clamp_i(x + t, 0, w - 1);
        acc += k7[t + 3] * static_cast<float>(row[xx]);
    }
    tmp[y * w + x] = acc;
}

__global__ void gaussian_blur_v_v1(
    const float* __restrict__ tmp,
    uint8_t* __restrict__ dst,
    const float* __restrict__ k7,
    int w,
    int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float acc = 0.0f;
    #pragma unroll
    for (int t = -3; t <= 3; ++t) {
        const int yy = clamp_i(y + t, 0, h - 1);
        acc += k7[t + 3] * tmp[yy * w + x];
    }
    const int iv = static_cast<int>(acc + 0.5f);
    dst[y * w + x] = static_cast<uint8_t>(clamp_i(iv, 0, 255));
}

__global__ void downsample_bilinear_v1(
    const uint8_t* __restrict__ src,
    int sw,
    int sh,
    uint8_t* __restrict__ dst,
    int dw,
    int dh) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;

    const float rx = static_cast<float>(sw) / static_cast<float>(dw);
    const float ry = static_cast<float>(sh) / static_cast<float>(dh);

    float sx = (static_cast<float>(x) + 0.5f) * rx - 0.5f;
    float sy = (static_cast<float>(y) + 0.5f) * ry - 0.5f;
    sx = clamp_f(sx, 0.0f, static_cast<float>(sw - 1));
    sy = clamp_f(sy, 0.0f, static_cast<float>(sh - 1));

    const int x0 = static_cast<int>(sx);
    const int y0 = static_cast<int>(sy);
    const int x1 = (x0 + 1 < sw) ? (x0 + 1) : (sw - 1);
    const int y1 = (y0 + 1 < sh) ? (y0 + 1) : (sh - 1);
    const float fx = sx - static_cast<float>(x0);
    const float fy = sy - static_cast<float>(y0);

    const uint8_t* r0 = src + y0 * sw;
    const uint8_t* r1 = src + y1 * sw;
    const float v00 = static_cast<float>(r0[x0]);
    const float v10 = static_cast<float>(r0[x1]);
    const float v01 = static_cast<float>(r1[x0]);
    const float v11 = static_cast<float>(r1[x1]);

    const float v0 = v00 + fx * (v10 - v00);
    const float v1 = v01 + fx * (v11 - v01);
    const int iv = static_cast<int>(v0 + fy * (v1 - v0) + 0.5f);
    dst[y * dw + x] = static_cast<uint8_t>(clamp_i(iv, 0, 255));
}

// ============================================================================
// Stage 2 Kernels: FAST-9 + Harris 5x5, 3x3 NMS + Atomic Compaction, IC Angle
// References: [R4], [R5], [R6], [R8], [R14]
// ============================================================================

__device__ __forceinline__ bool is_fast9_corner_dev(
    const uint8_t* __restrict__ img, int w, int x, int y, int thresh) {
    // Standard 16-pixel Bresenham circle of radius 3 [R4]
    const int c = static_cast<int>(img[y * w + x]);
    const int hi_t = c + thresh;
    const int lo_t = c - thresh;

    // 4-compass high-speed rejection test (indices 0, 4, 8, 12) [R4]
    const int c0  = static_cast<int>(img[(y - 3) * w + (x + 0)]);
    const int c4  = static_cast<int>(img[(y + 0) * w + (x + 3)]);
    const int c8  = static_cast<int>(img[(y + 3) * w + (x + 0)]);
    const int c12 = static_cast<int>(img[(y + 0) * w + (x - 3)]);

    const int n_hi = (c0 > hi_t) + (c4 > hi_t) + (c8 > hi_t) + (c12 > hi_t);
    const int n_lo = (c0 < lo_t) + (c4 < lo_t) + (c8 < lo_t) + (c12 < lo_t);
    if (n_hi < 3 && n_lo < 3) return false;

    const int dx[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
    const int dy[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};

    // Check if >= 9 contiguous pixels on the 16-pixel circle are brighter or darker [R4].
    // Scan 16 + 8 = 24 steps with wrap-around so arcs crossing index 15 -> 0 are caught.
    int run_hi = 0;
    int run_lo = 0;
    for (int k = 0; k < 16 + 8; ++k) {
        const int idx = k & 15;
        const int v = static_cast<int>(img[(y + dy[idx]) * w + (x + dx[idx])]);
        run_hi = (v > hi_t) ? (run_hi + 1) : 0;
        run_lo = (v < lo_t) ? (run_lo + 1) : 0;
        if (run_hi >= 9 || run_lo >= 9) return true;
    }
    return false;
}

__device__ __forceinline__ float harris_score_5x5_dev(
    const uint8_t* __restrict__ img, int w, int x, int y, float harris_k) {
    // 5x5 structure tensor Harris response R = det(M) - k * tr(M)^2 [R5]
    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    #pragma unroll
    for (int dy = -2; dy <= 2; ++dy) {
        const uint8_t* r_prev = img + (y + dy - 1) * w;
        const uint8_t* r_curr = img + (y + dy) * w;
        const uint8_t* r_next = img + (y + dy + 1) * w;
        #pragma unroll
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
    int w,
    int h,
    int border,
    int fast_thresh,
    float harris_k) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float score = 0.0f;
    if (x >= border && x < w - border && y >= border && y < h - border) {
        if (is_fast9_corner_dev(raw, w, x, y, fast_thresh)) {
            const float r = harris_score_5x5_dev(raw, w, x, y, harris_k);
            if (r > 0.0f) score = r;
        }
    }
    // Writing every pixel eliminates a separate cudaMemset pass on score_map [R14]
    score_map[y * w + x] = score;
}

__global__ void nms3x3_compact_v1(
    const float* __restrict__ score_map,
    int w,
    int h,
    int border,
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

    // 3x3 Non-Maximum Suppression with deterministic tie-breaking matching V0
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

    // Intensity centroid moments over circular ORB patch (radius = 15 -> 31x31 patch) [R6, R8]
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

// ============================================================================
// Stage 3 Kernel: 256-bit Rotated BRIEF Binary Descriptor
// References: [R7], [R8], [R14], [R17]
// Mapping: 1D grid, 128 threads/block, 1 thread = 1 keypoint
// ============================================================================

__global__ void rbrief_describe_v1(
    PyramidMetaV1 pyr,
    const float* __restrict__ kp_lx,
    const float* __restrict__ kp_ly,
    const float* __restrict__ kp_angle,
    const int* __restrict__ kp_level,
    const int8_t* __restrict__ pattern,  // 256 * 4 int8_t in global memory (V1)
    uint32_t* __restrict__ out_desc,     // n_kps * 8 uint32_t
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
    const float ca = cosf(ang);
    const float sa = sinf(ang);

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

            int rx1 = static_cast<int>(lroundf(cx + ca * p0 - sa * p1));
            int ry1 = static_cast<int>(lroundf(cy + sa * p0 + ca * p1));
            int rx2 = static_cast<int>(lroundf(cx + ca * p2 - sa * p3));
            int ry2 = static_cast<int>(lroundf(cy + sa * p2 + ca * p3));

            rx1 = clamp_i(rx1, 0, w - 1);
            ry1 = clamp_i(ry1, 0, h - 1);
            rx2 = clamp_i(rx2, 0, w - 1);
            ry2 = clamp_i(ry2, 0, h - 1);

            const uint8_t v1 = img[ry1 * w + rx1];
            const uint8_t v2 = img[ry2 * w + rx2];
            if (v1 < v2) {
                bits |= (1u << bit);
            }
        }
        dst[word] = bits;
    }
}

}  // namespace

// ============================================================================
// Public Entry Point: V1 CUDA Front-end (Stages 1-3)
// ============================================================================

void front_v1(const ImageRGB& img, const StitchConfig& cfg,
              DeviceFeatures& out, cudaStream_t s, StageTimings& t) {
    free_device_features(out);
    out.width = img.width;
    out.height = img.height;
    if (img.empty()) return;

    const int L = std::min(std::max(1, cfg.num_levels), MAX_PYR_LEVELS);
    CudaTimer timer;
    double s1_kernel_ms = 0.0;
    double s2_kernel_ms = 0.0;
    double s2_host_topk_ms = 0.0;
    double s3_kernel_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;

    // ------------------------------------------------------------------------
    // Precompute pyramid geometry (identical to V0 [R2, R8])
    // ------------------------------------------------------------------------
    int pyr_w[MAX_PYR_LEVELS] = {0};
    int pyr_h[MAX_PYR_LEVELS] = {0};
    float pyr_scale[MAX_PYR_LEVELS] = {1.0f};
    pyr_w[0] = img.width;
    pyr_h[0] = img.height;
    pyr_scale[0] = 1.0f;

    double inv_scale = 1.0;
    for (int l = 1; l < L; ++l) {
        inv_scale /= static_cast<double>(cfg.scale_factor);
        const int lw = std::max(64, static_cast<int>(std::round(img.width * inv_scale)));
        const int lh = std::max(48, static_cast<int>(std::round(img.height * inv_scale)));
        pyr_w[l] = lw;
        pyr_h[l] = lh;
        pyr_scale[l] = static_cast<float>(img.width) / static_cast<float>(lw);
    }

    // ------------------------------------------------------------------------
    // Single 256-byte-aligned contiguous device slab for all temporary buffers [R14].
    // Reduces ~22 cudaMalloc/cudaFree calls per image down to 1, keeps 256B memory
    // segment alignment, and aliases non-overlapping Stage-1/Stage-2 scratch buffers
    // (d_blur_tmp and d_score_map) to minimize VRAM footprint and boost L2 locality.
    // ------------------------------------------------------------------------
    auto align256 = [](size_t bytes) -> size_t {
        return (bytes + 255u) & ~static_cast<size_t>(255u);
    };

    const size_t rgb_bytes = img.data.size();
    const size_t l0_pixels = static_cast<size_t>(pyr_w[0]) * static_cast<size_t>(pyr_h[0]);
    const int max_cands = static_cast<int>(std::min<size_t>(l0_pixels, 250000u));
    const size_t max_kps_sz = static_cast<size_t>(std::max(1, cfg.max_keypoints));

    size_t slab_bytes = 0;
    const size_t off_rgb        = slab_bytes; slab_bytes += align256(rgb_bytes);
    const size_t off_float_work = slab_bytes; slab_bytes += align256(l0_pixels * sizeof(float)); // aliases d_blur_tmp (S1) & d_score_map (S2)
    const size_t off_gauss_k    = slab_bytes; slab_bytes += align256(7u * sizeof(float));
    const size_t off_pattern    = slab_bytes; slab_bytes += align256(256u * 4u * sizeof(int8_t));
    const size_t off_cands      = slab_bytes; slab_bytes += align256(static_cast<size_t>(max_cands) * sizeof(GpuCandidateV1));
    const size_t off_cand_cnt   = slab_bytes; slab_bytes += align256(sizeof(int));
    const size_t off_lx         = slab_bytes; slab_bytes += align256(max_kps_sz * sizeof(float));
    const size_t off_ly         = slab_bytes; slab_bytes += align256(max_kps_sz * sizeof(float));

    size_t off_raw[MAX_PYR_LEVELS] = {0};
    size_t off_smooth[MAX_PYR_LEVELS] = {0};
    for (int l = 0; l < L; ++l) {
        const size_t n_pix = static_cast<size_t>(pyr_w[l]) * static_cast<size_t>(pyr_h[l]);
        off_raw[l] = slab_bytes;    slab_bytes += align256(n_pix * sizeof(uint8_t));
        off_smooth[l] = slab_bytes; slab_bytes += align256(n_pix * sizeof(uint8_t));
    }

    uint8_t* d_slab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slab, slab_bytes));

    uint8_t* d_rgb           = d_slab + off_rgb;
    float* d_blur_tmp        = reinterpret_cast<float*>(d_slab + off_float_work);
    float* d_score_map       = reinterpret_cast<float*>(d_slab + off_float_work);
    float* d_gauss_k         = reinterpret_cast<float*>(d_slab + off_gauss_k);
    int8_t* d_pattern        = reinterpret_cast<int8_t*>(d_slab + off_pattern);
    GpuCandidateV1* d_cands  = reinterpret_cast<GpuCandidateV1*>(d_slab + off_cands);
    int* d_cand_count        = reinterpret_cast<int*>(d_slab + off_cand_cnt);
    float* d_lx              = reinterpret_cast<float*>(d_slab + off_lx);
    float* d_ly              = reinterpret_cast<float*>(d_slab + off_ly);
    uint8_t* d_raw[MAX_PYR_LEVELS] = {nullptr};
    uint8_t* d_smooth[MAX_PYR_LEVELS] = {nullptr};
    for (int l = 0; l < L; ++l) {
        d_raw[l]    = d_slab + off_raw[l];
        d_smooth[l] = d_slab + off_smooth[l];
    }

    // Compute 1D Gaussian weights directly from G(t) = exp(-t^2 / (2*sigma^2)) [R3]
    float h_gauss_k[2 * GAUSSIAN_RADIUS + 1];
    compute_gaussian_kernel_1d(GAUSSIAN_SIGMA, GAUSSIAN_RADIUS, h_gauss_k);
    int8_t h_pattern[256][4];
    get_brief_pattern(h_pattern);

    // Single upfront H2D batch: RGB image + Gaussian weights + rBRIEF pattern [R14]
    timer.start(s);
    CUDA_CHECK(cudaMemcpyAsync(d_rgb, img.data.data(), rgb_bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_gauss_k, h_gauss_k, 7u * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d_pattern, &h_pattern[0][0], 256u * 4u * sizeof(int8_t), cudaMemcpyHostToDevice, s));
    h2d_ms += static_cast<double>(timer.stop(s));

    // ------------------------------------------------------------------------
    // Stage 1: Grayscale + 6-Level Separable Gaussian Pyramid on GPU
    // ------------------------------------------------------------------------
    const dim3 block2d(16, 16);

    timer.start(s);
    {
        const dim3 grid0((pyr_w[0] + 15) / 16, (pyr_h[0] + 15) / 16);
        rgb_to_gray_v1<<<grid0, block2d, 0, s>>>(d_rgb, d_raw[0], pyr_w[0], pyr_h[0]);
        CUDA_CHECK(cudaGetLastError());

        gaussian_blur_h_v1<<<grid0, block2d, 0, s>>>(d_raw[0], d_blur_tmp, d_gauss_k, pyr_w[0], pyr_h[0]);
        CUDA_CHECK(cudaGetLastError());

        gaussian_blur_v_v1<<<grid0, block2d, 0, s>>>(d_blur_tmp, d_smooth[0], d_gauss_k, pyr_w[0], pyr_h[0]);
        CUDA_CHECK(cudaGetLastError());
    }

    for (int l = 1; l < L; ++l) {
        const dim3 gridl((pyr_w[l] + 15) / 16, (pyr_h[l] + 15) / 16);
        downsample_bilinear_v1<<<gridl, block2d, 0, s>>>(
            d_smooth[l - 1], pyr_w[l - 1], pyr_h[l - 1],
            d_raw[l], pyr_w[l], pyr_h[l]);
        CUDA_CHECK(cudaGetLastError());

        gaussian_blur_h_v1<<<gridl, block2d, 0, s>>>(d_raw[l], d_blur_tmp, d_gauss_k, pyr_w[l], pyr_h[l]);
        CUDA_CHECK(cudaGetLastError());

        gaussian_blur_v_v1<<<gridl, block2d, 0, s>>>(d_blur_tmp, d_smooth[l], d_gauss_k, pyr_w[l], pyr_h[l]);
        CUDA_CHECK(cudaGetLastError());
    }
    s1_kernel_ms += static_cast<double>(timer.stop(s));

    // ------------------------------------------------------------------------
    // Stage 2: FAST-9 + Harris + 3x3 NMS Compaction on GPU,
    //          Deterministic 8x5 Grid Top-K + Canonical Sort,
    //          Intensity Centroid Orientation on GPU
    // ------------------------------------------------------------------------
    double total_area = 0.0;
    for (int l = 0; l < L; ++l) {
        total_area += static_cast<double>(pyr_w[l]) * pyr_h[l];
    }
    std::vector<int> level_quota(L, 0);
    int assigned = 0;
    for (int l = 0; l < L; ++l) {
        const double frac = (static_cast<double>(pyr_w[l]) * pyr_h[l]) / total_area;
        level_quota[l] = std::max(10, static_cast<int>(std::round(cfg.max_keypoints * frac)));
        assigned += level_quota[l];
    }
    level_quota[0] += (cfg.max_keypoints - assigned);

    const int border = cfg.border_margin;
    const int grid_x = 8;
    const int grid_y = 5;
    const int num_cells = grid_x * grid_y;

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
        const int w = pyr_w[l];
        const int h = pyr_h[l];
        if (w <= 2 * border + 4 || h <= 2 * border + 4) continue;

        const int avail_w = w - 2 * border;
        const int avail_h = h - 2 * border;
        const dim3 grid_full((w + 15) / 16, (h + 15) / 16);
        const dim3 grid_inner((avail_w + 15) / 16, (avail_h + 15) / 16);

        CUDA_CHECK(cudaMemsetAsync(d_cand_count, 0, sizeof(int), s));

        timer.start(s);
        fast9_harris_v1<<<grid_full, block2d, 0, s>>>(
            d_raw[l], d_score_map, w, h, border, cfg.fast_threshold, cfg.harris_k);
        CUDA_CHECK(cudaGetLastError());

        nms3x3_compact_v1<<<grid_inner, block2d, 0, s>>>(
            d_score_map, w, h, border, d_cands, d_cand_count, max_cands);
        CUDA_CHECK(cudaGetLastError());
        s2_kernel_ms += static_cast<double>(timer.stop(s));

        int h_count = 0;
        timer.start(s);
        CUDA_CHECK(cudaMemcpyAsync(&h_count, d_cand_count, sizeof(int), cudaMemcpyDeviceToHost, s));
        d2h_ms += static_cast<double>(timer.stop(s));

        if (h_count <= 0) continue;
        if (h_count > max_cands) h_count = max_cands;

        h_cands.resize(static_cast<size_t>(h_count));
        timer.start(s);
        CUDA_CHECK(cudaMemcpyAsync(
            h_cands.data(), d_cands,
            static_cast<size_t>(h_count) * sizeof(GpuCandidateV1),
            cudaMemcpyDeviceToHost, s));
        d2h_ms += static_cast<double>(timer.stop(s));

        // Grid-stratified 8x5 Top-K selection on compacted candidates (identical policy to V0)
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
            kp.x = kp.lx * pyr_scale[l];
            kp.y = kp.ly * pyr_scale[l];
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
            for (int i = 0; i < take; ++i) {
                level_kept.push_back(bucket[i]);
            }
            for (size_t i = static_cast<size_t>(take); i < bucket.size(); ++i) {
                overflow.push_back(bucket[i]);
            }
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

    // Canonical deterministic ordering across V0 and GPU V1..V4 (D4)
    auto t_sort_s = HostClock::now();
    std::sort(selected_kps.begin(), selected_kps.end(), [](const Keypoint& a, const Keypoint& b) {
        if (a.level != b.level) return a.level < b.level;
        if (a.score != b.score) return a.score > b.score;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
    auto t_sort_e = HostClock::now();
    s2_host_topk_ms += host_ms(t_sort_s, t_sort_e);

    const int n_kps = std::min(static_cast<int>(selected_kps.size()), static_cast<int>(max_kps_sz));
    out.n = n_kps;

    if (n_kps > 0) {
        // Pack SoA host arrays for coalesced H2D upload into DeviceFeatures [R14]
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

        timer.start(s);
        CUDA_CHECK(cudaMemcpyAsync(out.x,     hx.data(),     static_cast<size_t>(n_kps) * sizeof(float), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(out.y,     hy.data(),     static_cast<size_t>(n_kps) * sizeof(float), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(out.score, hscore.data(), static_cast<size_t>(n_kps) * sizeof(float), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(out.level, hlevel.data(), static_cast<size_t>(n_kps) * sizeof(int),   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_lx,      hlx.data(),    static_cast<size_t>(n_kps) * sizeof(float), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(d_ly,      hly.data(),    static_cast<size_t>(n_kps) * sizeof(float), cudaMemcpyHostToDevice, s));
        h2d_ms += static_cast<double>(timer.stop(s));

        PyramidMetaV1 meta;
        for (int l = 0; l < MAX_PYR_LEVELS; ++l) {
            meta.smooth[l] = (l < L) ? d_smooth[l] : nullptr;
            meta.w[l] = (l < L) ? pyr_w[l] : 0;
            meta.h[l] = (l < L) ? pyr_h[l] : 0;
        }

        const int block1d = 128;
        const int grid1d = (n_kps + block1d - 1) / block1d;

        // Stage 2 Pass 4: Intensity Centroid Orientation on GPU [R6, R8, R14]
        timer.start(s);
        ic_orientation_v1<<<grid1d, block1d, 0, s>>>(
            meta, d_lx, d_ly, out.level, out.angle, n_kps);
        CUDA_CHECK(cudaGetLastError());
        s2_kernel_ms += static_cast<double>(timer.stop(s));

        // --------------------------------------------------------------------
        // Stage 3: 256-bit Rotated BRIEF Descriptors on GPU [R7, R8, R14]
        // Output stays resident in `out` (SoA) for direct handoff to Stage 4.
        // --------------------------------------------------------------------
        timer.start(s);
        rbrief_describe_v1<<<grid1d, block1d, 0, s>>>(
            meta, d_lx, d_ly, out.angle, out.level, d_pattern, out.desc, n_kps);
        CUDA_CHECK(cudaGetLastError());
        s3_kernel_ms += static_cast<double>(timer.stop(s));
    }

    CUDA_CHECK(cudaFree(d_slab));

    // Accumulate timings across Image A + Image B (same convention as front_v0)
    t.stage1_preproc_ms += s1_kernel_ms;
    t.stage2_detect_ms += (s2_kernel_ms + s2_host_topk_ms);
    t.stage3_describe_ms += s3_kernel_ms;
    t.total_kernel_ms += (s1_kernel_ms + s2_kernel_ms + s3_kernel_ms);
    t.h2d_transfer_ms += h2d_ms;
    t.d2h_transfer_ms += d2h_ms;
}

REGISTER_FRONT_VERSION(1, front_v1)
