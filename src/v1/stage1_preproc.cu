/**
 * @file v1/stage1_preproc.cu
 * @brief V1 Basic CUDA — Stage 1 (Preprocessing):
 *        Direct 1-thread-per-pixel GPU parallelization of V0 Stage 1 using global memory only.
 *          - rgb_to_gray_v1         : 2D 16x16, ITU-R BT.601 luma [R1]
 *          - gaussian_blur_h_v1     : 2D 16x16, 7-tap horizontal Gaussian (global mem) [R3]
 *          - gaussian_blur_v_v1     : 2D 16x16, 7-tap vertical Gaussian (global mem) [R3]
 *          - downsample_bilinear_v1 : 2D 16x16, half-pixel bilinear downsampling [R2, R3]
 */

#include "internal.cuh"

#include <algorithm>
#include <cmath>

namespace v1 {
namespace {

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ float clamp_f(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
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
    int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const uint8_t* row = src + y * w;
    float acc = 0.0f;
    for (int t = -GAUSSIAN_RADIUS; t <= GAUSSIAN_RADIUS; ++t) {
        const int xx = clamp_i(x + t, 0, w - 1);
        acc += k7[t + GAUSSIAN_RADIUS] * static_cast<float>(row[xx]);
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
        const int yy = clamp_i(y + t, 0, h - 1);
        acc += k7[t + GAUSSIAN_RADIUS] * tmp[yy * w + x];
    }
    const int iv = static_cast<int>(acc + 0.5f);
    dst[y * w + x] = static_cast<uint8_t>(clamp_i(iv, 0, 255));
}

__global__ void downsample_bilinear_v1(
    const uint8_t* __restrict__ src, int sw, int sh,
    uint8_t* __restrict__ dst, int dw, int dh) {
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

}  // namespace

void launch_stage1_on_device(const uint8_t* d_rgb, float* d_blur_tmp,
                             const float* d_gauss_k,
                             uint8_t* const* d_raw, uint8_t* const* d_smooth,
                             const int* w, const int* h, int num_levels,
                             cudaStream_t stream, double& out_kernel_ms) {
    const dim3 block(16, 16);
    CudaTimer timer;
    timer.start(stream);
    {
        const dim3 grid0((w[0] + 15) / 16, (h[0] + 15) / 16);
        rgb_to_gray_v1<<<grid0, block, 0, stream>>>(d_rgb, d_raw[0], w[0], h[0]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_h_v1<<<grid0, block, 0, stream>>>(d_raw[0], d_blur_tmp, d_gauss_k, w[0], h[0]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_v_v1<<<grid0, block, 0, stream>>>(d_blur_tmp, d_smooth[0], d_gauss_k, w[0], h[0]);
        CUDA_CHECK(cudaGetLastError());
    }
    for (int l = 1; l < num_levels; ++l) {
        const dim3 gridl((w[l] + 15) / 16, (h[l] + 15) / 16);
        downsample_bilinear_v1<<<gridl, block, 0, stream>>>(
            d_smooth[l - 1], w[l - 1], h[l - 1], d_raw[l], w[l], h[l]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_h_v1<<<gridl, block, 0, stream>>>(d_raw[l], d_blur_tmp, d_gauss_k, w[l], h[l]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_v_v1<<<gridl, block, 0, stream>>>(d_blur_tmp, d_smooth[l], d_gauss_k, w[l], h[l]);
        CUDA_CHECK(cudaGetLastError());
    }
    out_kernel_ms = static_cast<double>(timer.stop(stream));
}

void run_stage1_preproc(const ImageRGB& img, const StitchConfig& cfg,
                        PyramidGpuV1& pyr, StageTimings& t) {
    pyr.release();
    const int L = std::min(std::max(1, cfg.num_levels), MAX_PYR_LEVELS);
    pyr.num_levels = L;
    pyr.w[0] = img.width;
    pyr.h[0] = img.height;
    pyr.scale[0] = 1.0f;

    double inv_scale = 1.0;
    for (int l = 1; l < L; ++l) {
        inv_scale /= static_cast<double>(cfg.scale_factor);
        const int lw = std::max(64, static_cast<int>(std::round(img.width * inv_scale)));
        const int lh = std::max(48, static_cast<int>(std::round(img.height * inv_scale)));
        pyr.w[l] = lw;
        pyr.h[l] = lh;
        pyr.scale[l] = static_cast<float>(img.width) / static_cast<float>(lw);
    }

    // Straightforward per-buffer device allocations (global memory)
    const size_t rgb_bytes = img.data.size();
    const size_t l0_pixels = static_cast<size_t>(pyr.w[0]) * static_cast<size_t>(pyr.h[0]);

    uint8_t* d_rgb = nullptr;
    float* d_blur_tmp = nullptr;
    float* d_gauss_k = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rgb, rgb_bytes));
    CUDA_CHECK(cudaMalloc(&d_blur_tmp, l0_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gauss_k, (2 * GAUSSIAN_RADIUS + 1) * sizeof(float)));

    for (int l = 0; l < L; ++l) {
        const size_t n_pix = static_cast<size_t>(pyr.w[l]) * static_cast<size_t>(pyr.h[l]);
        CUDA_CHECK(cudaMalloc(&pyr.d_raw[l], n_pix * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&pyr.d_smooth[l], n_pix * sizeof(uint8_t)));
    }

    float h_gauss_k[2 * GAUSSIAN_RADIUS + 1];
    compute_gaussian_kernel_1d(GAUSSIAN_SIGMA, GAUSSIAN_RADIUS, h_gauss_k);

    CudaTimer timer;
    timer.start();
    CUDA_CHECK(cudaMemcpy(d_rgb, img.data.data(), rgb_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gauss_k, h_gauss_k, sizeof(h_gauss_k), cudaMemcpyHostToDevice));
    t.h2d_transfer_ms += static_cast<double>(timer.stop());

    const dim3 block(16, 16);
    timer.start();
    {
        const dim3 grid0((pyr.w[0] + 15) / 16, (pyr.h[0] + 15) / 16);
        rgb_to_gray_v1<<<grid0, block>>>(d_rgb, pyr.d_raw[0], pyr.w[0], pyr.h[0]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_h_v1<<<grid0, block>>>(pyr.d_raw[0], d_blur_tmp, d_gauss_k, pyr.w[0], pyr.h[0]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_v_v1<<<grid0, block>>>(d_blur_tmp, pyr.d_smooth[0], d_gauss_k, pyr.w[0], pyr.h[0]);
        CUDA_CHECK(cudaGetLastError());
    }
    for (int l = 1; l < L; ++l) {
        const dim3 gridl((pyr.w[l] + 15) / 16, (pyr.h[l] + 15) / 16);
        downsample_bilinear_v1<<<gridl, block>>>(
            pyr.d_smooth[l - 1], pyr.w[l - 1], pyr.h[l - 1],
            pyr.d_raw[l], pyr.w[l], pyr.h[l]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_h_v1<<<gridl, block>>>(pyr.d_raw[l], d_blur_tmp, d_gauss_k, pyr.w[l], pyr.h[l]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_v_v1<<<gridl, block>>>(d_blur_tmp, pyr.d_smooth[l], d_gauss_k, pyr.w[l], pyr.h[l]);
        CUDA_CHECK(cudaGetLastError());
    }
    const double s1_ms = static_cast<double>(timer.stop());

    CUDA_CHECK(cudaFree(d_rgb));
    CUDA_CHECK(cudaFree(d_blur_tmp));
    CUDA_CHECK(cudaFree(d_gauss_k));

    t.stage1_preproc_ms += s1_ms;
    t.total_kernel_ms += s1_ms;
}

}  // namespace v1
