/**
 * @file v1/stage1_preproc.cu
 * @brief V1 Basic CUDA — Stage 1 (Preprocessing):
 *        Direct 1-thread-per-pixel GPU parallelization of V0 Stage 1 using global memory only.
 *          - rgb_to_gray_v1         : 2D 16x16, ITU-R BT.601 luma
 *          - gaussian_blur_h_v1     : 2D 16x16, 7-tap horizontal Gaussian (global mem)
 *          - gaussian_blur_v_v1     : 2D 16x16, 7-tap vertical Gaussian (global mem)
 *          - downsample_bilinear_v1 : 2D 16x16, half-pixel bilinear downsampling
 */

#include "internal.cuh"

namespace v1 {
namespace {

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
    // ITU-R BT.601 luma formula: Y = 0.299 R + 0.587 G + 0.114 B (non-fused IEEE-754 to match CPU)
    const float y_rg = __fadd_rn(__fmul_rn(0.299f, r), __fmul_rn(0.587f, g));
    const float y_rgb = __fadd_rn(y_rg, __fmul_rn(0.114f, b));
    const int lum = static_cast<int>(__fadd_rn(y_rgb, 0.5f));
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
        const dim3 grid0(helper::div_up(w[0], 16), helper::div_up(h[0], 16));
        rgb_to_gray_v1<<<grid0, block, 0, stream>>>(d_rgb, d_raw[0], w[0], h[0]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_h_v1<<<grid0, block, 0, stream>>>(d_raw[0], d_blur_tmp, d_gauss_k, w[0], h[0]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_v_v1<<<grid0, block, 0, stream>>>(d_blur_tmp, d_smooth[0], d_gauss_k, w[0], h[0]);
        CUDA_CHECK(cudaGetLastError());
    }
    for (int l = 1; l < num_levels; ++l) {
        const dim3 gridl(helper::div_up(w[l], 16), helper::div_up(h[l], 16));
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
                        helper::PyramidGpu& pyr, StageTimings& t) {
    pyr.release();
    helper::compute_pyramid_geometry(
        img.width, img.height, cfg, pyr.num_levels, pyr.w, pyr.h, pyr.scale);

    const size_t rgb_bytes = img.data.size();
    const size_t l0_pixels = static_cast<size_t>(pyr.w[0]) * static_cast<size_t>(pyr.h[0]);

    uint8_t* d_rgb = nullptr;
    float* d_blur_tmp = nullptr;
    float* d_gauss_k = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rgb, rgb_bytes));
    CUDA_CHECK(cudaMalloc(&d_blur_tmp, l0_pixels * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gauss_k, (2 * GAUSSIAN_RADIUS + 1) * sizeof(float)));

    for (int l = 0; l < pyr.num_levels; ++l) {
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

    double s1_ms = 0.0;
    launch_stage1_on_device(d_rgb, d_blur_tmp, d_gauss_k,
                            pyr.d_raw, pyr.d_smooth, pyr.w, pyr.h, pyr.num_levels,
                            nullptr, s1_ms);

    CUDA_CHECK(cudaFree(d_rgb));
    CUDA_CHECK(cudaFree(d_blur_tmp));
    CUDA_CHECK(cudaFree(d_gauss_k));

    t.stage1_preproc_ms += s1_ms;
    t.total_kernel_ms += s1_ms;
}

}  // namespace v1
