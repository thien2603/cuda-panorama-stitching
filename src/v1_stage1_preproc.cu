/**
 * @file v1_stage1_preproc.cu
 * @brief V1 Stage 1 (CUDA): ITU-R BT.601 grayscale [R1], separable 7x7 Gaussian blur
 *        [R3, R15], and 6-level bilinear pyramid [R2, R3] using a single 256-byte-aligned
 *        contiguous device slab [R14].
 */

#include "v1_internal.cuh"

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
    #pragma unroll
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
    #pragma unroll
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

void run_stage1_preproc(const ImageRGB& img, const StitchConfig& cfg,
                        FrontSlabV1& slab, cudaStream_t s, StageTimings& t) {
    const int L = std::min(std::max(1, cfg.num_levels), MAX_PYR_LEVELS);
    slab.num_levels = L;
    slab.pyr_w[0] = img.width;
    slab.pyr_h[0] = img.height;
    slab.pyr_scale[0] = 1.0f;

    double inv_scale = 1.0;
    for (int l = 1; l < L; ++l) {
        inv_scale /= static_cast<double>(cfg.scale_factor);
        const int lw = std::max(64, static_cast<int>(std::round(img.width * inv_scale)));
        const int lh = std::max(48, static_cast<int>(std::round(img.height * inv_scale)));
        slab.pyr_w[l] = lw;
        slab.pyr_h[l] = lh;
        slab.pyr_scale[l] = static_cast<float>(img.width) / static_cast<float>(lw);
    }

    auto align256 = [](size_t bytes) -> size_t {
        return (bytes + 255u) & ~static_cast<size_t>(255u);
    };

    const size_t rgb_bytes = img.data.size();
    const size_t l0_pixels = static_cast<size_t>(slab.pyr_w[0]) * static_cast<size_t>(slab.pyr_h[0]);
    slab.max_cands = static_cast<int>(std::min<size_t>(l0_pixels, 250000u));
    slab.max_kps = static_cast<size_t>(std::max(1, cfg.max_keypoints));

    size_t total_bytes = 0;
    const size_t off_rgb      = total_bytes; total_bytes += align256(rgb_bytes);
    const size_t off_float    = total_bytes; total_bytes += align256(l0_pixels * sizeof(float));
    const size_t off_gauss_k  = total_bytes; total_bytes += align256((2 * GAUSSIAN_RADIUS + 1) * sizeof(float));
    const size_t off_pattern  = total_bytes; total_bytes += align256(256u * 4u * sizeof(int8_t));
    const size_t off_cands    = total_bytes; total_bytes += align256(static_cast<size_t>(slab.max_cands) * sizeof(GpuCandidateV1));
    const size_t off_cand_cnt = total_bytes; total_bytes += align256(sizeof(int));
    const size_t off_lx       = total_bytes; total_bytes += align256(slab.max_kps * sizeof(float));
    const size_t off_ly       = total_bytes; total_bytes += align256(slab.max_kps * sizeof(float));

    size_t off_raw[MAX_PYR_LEVELS] = {0};
    size_t off_smooth[MAX_PYR_LEVELS] = {0};
    for (int l = 0; l < L; ++l) {
        const size_t n_pix = static_cast<size_t>(slab.pyr_w[l]) * static_cast<size_t>(slab.pyr_h[l]);
        off_raw[l] = total_bytes;    total_bytes += align256(n_pix * sizeof(uint8_t));
        off_smooth[l] = total_bytes; total_bytes += align256(n_pix * sizeof(uint8_t));
    }

    CUDA_CHECK(cudaMalloc(&slab.d_slab, total_bytes));
    slab.d_rgb        = slab.d_slab + off_rgb;
    slab.d_blur_tmp   = reinterpret_cast<float*>(slab.d_slab + off_float);
    slab.d_score_map  = reinterpret_cast<float*>(slab.d_slab + off_float);
    slab.d_gauss_k    = reinterpret_cast<float*>(slab.d_slab + off_gauss_k);
    slab.d_pattern    = reinterpret_cast<int8_t*>(slab.d_slab + off_pattern);
    slab.d_cands      = reinterpret_cast<GpuCandidateV1*>(slab.d_slab + off_cands);
    slab.d_cand_count = reinterpret_cast<int*>(slab.d_slab + off_cand_cnt);
    slab.d_lx         = reinterpret_cast<float*>(slab.d_slab + off_lx);
    slab.d_ly         = reinterpret_cast<float*>(slab.d_slab + off_ly);
    for (int l = 0; l < L; ++l) {
        slab.d_raw[l]    = slab.d_slab + off_raw[l];
        slab.d_smooth[l] = slab.d_slab + off_smooth[l];
    }

    // Compute 1D Gaussian kernel from G(t) = exp(-t^2 / (2*sigma^2)) [R3] & BRIEF pattern [R7]
    float h_gauss_k[2 * GAUSSIAN_RADIUS + 1];
    compute_gaussian_kernel_1d(GAUSSIAN_SIGMA, GAUSSIAN_RADIUS, h_gauss_k);
    int8_t h_pattern[256][4];
    get_brief_pattern(h_pattern);

    CudaTimer timer;
    timer.start(s);
    CUDA_CHECK(cudaMemcpyAsync(slab.d_rgb, img.data.data(), rgb_bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(slab.d_gauss_k, h_gauss_k, sizeof(h_gauss_k), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(slab.d_pattern, &h_pattern[0][0], 256u * 4u * sizeof(int8_t), cudaMemcpyHostToDevice, s));
    t.h2d_transfer_ms += static_cast<double>(timer.stop(s));

    const dim3 block2d(16, 16);
    timer.start(s);
    {
        const dim3 grid0((slab.pyr_w[0] + 15) / 16, (slab.pyr_h[0] + 15) / 16);
        rgb_to_gray_v1<<<grid0, block2d, 0, s>>>(slab.d_rgb, slab.d_raw[0], slab.pyr_w[0], slab.pyr_h[0]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_h_v1<<<grid0, block2d, 0, s>>>(slab.d_raw[0], slab.d_blur_tmp, slab.d_gauss_k, slab.pyr_w[0], slab.pyr_h[0]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_v_v1<<<grid0, block2d, 0, s>>>(slab.d_blur_tmp, slab.d_smooth[0], slab.d_gauss_k, slab.pyr_w[0], slab.pyr_h[0]);
        CUDA_CHECK(cudaGetLastError());
    }
    for (int l = 1; l < L; ++l) {
        const dim3 gridl((slab.pyr_w[l] + 15) / 16, (slab.pyr_h[l] + 15) / 16);
        downsample_bilinear_v1<<<gridl, block2d, 0, s>>>(
            slab.d_smooth[l - 1], slab.pyr_w[l - 1], slab.pyr_h[l - 1],
            slab.d_raw[l], slab.pyr_w[l], slab.pyr_h[l]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_h_v1<<<gridl, block2d, 0, s>>>(slab.d_raw[l], slab.d_blur_tmp, slab.d_gauss_k, slab.pyr_w[l], slab.pyr_h[l]);
        CUDA_CHECK(cudaGetLastError());
        gaussian_blur_v_v1<<<gridl, block2d, 0, s>>>(slab.d_blur_tmp, slab.d_smooth[l], slab.d_gauss_k, slab.pyr_w[l], slab.pyr_h[l]);
        CUDA_CHECK(cudaGetLastError());
    }
    const double s1_ms = static_cast<double>(timer.stop(s));
    t.stage1_preproc_ms += s1_ms;
    t.total_kernel_ms += s1_ms;
}

}  // namespace v1
