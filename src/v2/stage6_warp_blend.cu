/**
 * @file v2/stage6_warp_blend.cu
 * @brief V2 Stage 6 (CUDA Memory Hierarchy):
 *        - __constant__ memory for inverse homography H_inv (1-cycle warp broadcast)
 *        - __shared__ block-level privatization in gain_comp_v2 (cuts global atomicAdd up to 256x)
 *        - Read-only texture/L1 data cache (__ldg) + 32x8 coalesced warp layout in warp_blend_v2
 */

#include "internal.cuh"
#include "helper/warp_blend.cuh"

namespace v2 {
namespace {

__constant__ double c_H_inv_v2[9];

// Block-level shared-memory privatization reduces global atomic contention by up to 256x
__global__ void gain_comp_v2(
    const uint8_t* __restrict__ img_a, int wa, int ha,
    const uint8_t* __restrict__ img_b, int wb, int hb,
    unsigned long long* __restrict__ out_accum) {
    __shared__ unsigned int s_acc[7];
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 7) s_acc[tid] = 0u;
    __syncthreads();

    const int ax = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int ay = (blockIdx.y * blockDim.y + threadIdx.y) * 4;

    if (ax < wa && ay < ha) {
        const double bw = c_H_inv_v2[6] * ax + c_H_inv_v2[7] * ay + c_H_inv_v2[8];
        if (bw > 1e-5) {
            const double bx = (c_H_inv_v2[0] * ax + c_H_inv_v2[1] * ay + c_H_inv_v2[2]) / bw;
            const double by = (c_H_inv_v2[3] * ax + c_H_inv_v2[4] * ay + c_H_inv_v2[5]) / bw;
            if (bx >= 0.0 && bx <= static_cast<double>(wb - 1) &&
                by >= 0.0 && by <= static_cast<double>(hb - 1)) {
                const int bxi = static_cast<int>(bx + 0.5);
                const int byi = static_cast<int>(by + 0.5);
                const size_t ia = (static_cast<size_t>(ay) * wa + ax) * 3u;
                const size_t ib = (static_cast<size_t>(byi) * wb + bxi) * 3u;
                atomicAdd(&s_acc[0], static_cast<unsigned int>(__ldg(&img_a[ia + 0])));
                atomicAdd(&s_acc[1], static_cast<unsigned int>(__ldg(&img_a[ia + 1])));
                atomicAdd(&s_acc[2], static_cast<unsigned int>(__ldg(&img_a[ia + 2])));
                atomicAdd(&s_acc[3], static_cast<unsigned int>(__ldg(&img_b[ib + 0])));
                atomicAdd(&s_acc[4], static_cast<unsigned int>(__ldg(&img_b[ib + 1])));
                atomicAdd(&s_acc[5], static_cast<unsigned int>(__ldg(&img_b[ib + 2])));
                atomicAdd(&s_acc[6], 1u);
            }
        }
    }
    __syncthreads();

    if (tid < 7 && s_acc[tid] > 0u) {
        atomicAdd(&out_accum[tid], static_cast<unsigned long long>(s_acc[tid]));
    }
}

// Inverse bilinear warp with __constant__ H_inv, read-only texture/L1 cache (__ldg), 32x8 coalescing
__global__ void warp_blend_v2(
    const uint8_t* __restrict__ img_a, int wa, int ha,
    const uint8_t* __restrict__ img_b, int wb, int hb,
    int off_x, int off_y,
    int out_w, int out_h,
    float gain0, float gain1, float gain2,
    uint8_t* __restrict__ out_pano) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= out_w || cy >= out_h) return;

    const size_t io = (static_cast<size_t>(cy) * out_w + cx) * 3u;
    const int ax = cx + off_x;
    const int ay = cy + off_y;
    const bool in_a = (ax >= 0 && ax < wa && ay >= 0 && ay < ha);

    const double bw = c_H_inv_v2[6] * ax + c_H_inv_v2[7] * ay + c_H_inv_v2[8];
    double bx = 0.0, by = 0.0;
    bool in_b = false;
    if (bw > 1e-5) {
        const double inv_bw = 1.0 / bw;
        bx = (c_H_inv_v2[0] * ax + c_H_inv_v2[1] * ay + c_H_inv_v2[2]) * inv_bw;
        by = (c_H_inv_v2[3] * ax + c_H_inv_v2[4] * ay + c_H_inv_v2[5]) * inv_bw;
        in_b = (bx >= 0.0 && bx <= static_cast<double>(wb - 1) &&
                by >= 0.0 && by <= static_cast<double>(hb - 1));
    }

    if (!in_a && !in_b) {
        out_pano[io + 0] = 0;
        out_pano[io + 1] = 0;
        out_pano[io + 2] = 0;
        return;
    }

    if (in_a && !in_b) {
        const size_t ia = (static_cast<size_t>(ay) * wa + ax) * 3u;
        out_pano[io + 0] = __ldg(&img_a[ia + 0]);
        out_pano[io + 1] = __ldg(&img_a[ia + 1]);
        out_pano[io + 2] = __ldg(&img_a[ia + 2]);
        return;
    }

    const int x0 = static_cast<int>(bx);
    const int y0 = static_cast<int>(by);
    const int x1 = (x0 + 1 < wb) ? (x0 + 1) : (wb - 1);
    const int y1 = (y0 + 1 < hb) ? (y0 + 1) : (hb - 1);
    const float fx = static_cast<float>(bx - x0);
    const float fy = static_cast<float>(by - y0);

    const size_t i00 = (static_cast<size_t>(y0) * wb + x0) * 3u;
    const size_t i10 = (static_cast<size_t>(y0) * wb + x1) * 3u;
    const size_t i01 = (static_cast<size_t>(y1) * wb + x0) * 3u;
    const size_t i11 = (static_cast<size_t>(y1) * wb + x1) * 3u;

    const float gains[3] = {gain0, gain1, gain2};
    float cb[3];
    for (int c = 0; c < 3; ++c) {
        const float p00 = static_cast<float>(__ldg(&img_b[i00 + c]));
        const float p10 = static_cast<float>(__ldg(&img_b[i10 + c]));
        const float p01 = static_cast<float>(__ldg(&img_b[i01 + c]));
        const float p11 = static_cast<float>(__ldg(&img_b[i11 + c]));
        const float v0 = p00 + fx * (p10 - p00);
        const float v1 = p01 + fx * (p11 - p01);
        cb[c] = helper::clamp_f((v0 + fy * (v1 - v0)) * gains[c], 0.0f, 255.0f);
    }

    if (!in_a) {
        out_pano[io + 0] = static_cast<uint8_t>(cb[0] + 0.5f);
        out_pano[io + 1] = static_cast<uint8_t>(cb[1] + 0.5f);
        out_pano[io + 2] = static_cast<uint8_t>(cb[2] + 0.5f);
    } else {
        const float w_a = helper::edge_feather_weight(static_cast<float>(ax), static_cast<float>(ay), wa, ha);
        const float w_b = helper::edge_feather_weight(static_cast<float>(bx), static_cast<float>(by), wb, hb);
        const float inv_sum = 1.0f / (w_a + w_b);
        const size_t ia = (static_cast<size_t>(ay) * wa + ax) * 3u;
        for (int c = 0; c < 3; ++c) {
            const float ca_val = static_cast<float>(__ldg(&img_a[ia + c]));
            const float blended = (w_a * ca_val + w_b * cb[c]) * inv_sum;
            const int iv = static_cast<int>(blended + 0.5f);
            out_pano[io + c] = static_cast<uint8_t>(helper::clamp_i(iv, 0, 255));
        }
    }
}

}  // namespace

void launch_stage6_on_device(const uint8_t* d_img_a, int wa, int ha,
                             const uint8_t* d_img_b, int wb, int hb,
                             const double H_inv[9], int off_x, int off_y,
                             int out_w, int out_h, bool enable_gain_comp,
                             unsigned long long* d_accum,
                             uint8_t* d_out, cudaStream_t stream,
                             double& out_kernel_ms, double& out_d2h_ms) {
    out_kernel_ms = 0.0;
    out_d2h_ms = 0.0;

    CUDA_CHECK(cudaMemcpyToSymbolAsync(c_H_inv_v2, H_inv, 9u * sizeof(double), 0,
                                       cudaMemcpyHostToDevice, stream));

    CudaTimer timer;
    float gain[3] = {1.0f, 1.0f, 1.0f};

    if (enable_gain_comp) {
        CUDA_CHECK(cudaMemsetAsync(d_accum, 0, 7u * sizeof(unsigned long long), stream));
        const int gw = helper::div_up(wa, 4);
        const int gh = helper::div_up(ha, 4);
        const dim3 block_g(32, 8);
        const dim3 grid_g(helper::div_up(gw, 32), helper::div_up(gh, 8));

        timer.start(stream);
        gain_comp_v2<<<grid_g, block_g, 0, stream>>>(d_img_a, wa, ha, d_img_b, wb, hb, d_accum);
        CUDA_CHECK(cudaGetLastError());
        out_kernel_ms += static_cast<double>(timer.stop(stream));

        unsigned long long h_accum[7] = {0};
        timer.start(stream);
        CUDA_CHECK(cudaMemcpyAsync(h_accum, d_accum, 7u * sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, stream));
        out_d2h_ms += static_cast<double>(timer.stop(stream));

        helper::compute_rgb_gains(h_accum, gain);
    }

    const dim3 block_w(32, 8);
    const dim3 grid_w(helper::div_up(out_w, 32), helper::div_up(out_h, 8));
    timer.start(stream);
    warp_blend_v2<<<grid_w, block_w, 0, stream>>>(
        d_img_a, wa, ha, d_img_b, wb, hb,
        off_x, off_y, out_w, out_h,
        gain[0], gain[1], gain[2], d_out);
    CUDA_CHECK(cudaGetLastError());
    out_kernel_ms += static_cast<double>(timer.stop(stream));
}

void run_stage6_warp_blend(const ImageRGB& img_a, const ImageRGB& img_b,
                           bool h_ok, const StitchConfig& cfg, StitchResult& res) {
    double H_inv[9];
    helper::CanvasBounds cb;
    if (!helper::compute_panorama_canvas(img_a, img_b, h_ok, res, H_inv, cb)) {
        helper::fail_stage6_canvas(img_a, h_ok, res);
        return;
    }

    const size_t bytes_a = img_a.data.size();
    const size_t bytes_b = img_b.data.size();
    const size_t bytes_out = static_cast<size_t>(cb.out_w) * static_cast<size_t>(cb.out_h) * 3u;

    uint8_t *d_img_a = nullptr, *d_img_b = nullptr, *d_out = nullptr;
    unsigned long long* d_accum = nullptr;
    CUDA_CHECK(cudaMalloc(&d_img_a, bytes_a));
    CUDA_CHECK(cudaMalloc(&d_img_b, bytes_b));
    CUDA_CHECK(cudaMalloc(&d_out, bytes_out));
    CUDA_CHECK(cudaMalloc(&d_accum, 7u * sizeof(unsigned long long)));

    CudaTimer timer;
    timer.start();
    CUDA_CHECK(cudaMemcpy(d_img_a, img_a.data.data(), bytes_a, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_img_b, img_b.data.data(), bytes_b, cudaMemcpyHostToDevice));
    res.timings.h2d_transfer_ms += static_cast<double>(timer.stop());

    double s6_kernel_ms = 0.0, s6_d2h_ms = 0.0;
    launch_stage6_on_device(
        d_img_a, img_a.width, img_a.height,
        d_img_b, img_b.width, img_b.height,
        H_inv, cb.off_x, cb.off_y, cb.out_w, cb.out_h, cfg.enable_gain_comp,
        d_accum, d_out, nullptr, s6_kernel_ms, s6_d2h_ms);

    res.panorama.width = cb.out_w;
    res.panorama.height = cb.out_h;
    res.panorama.data.resize(bytes_out);
    timer.start();
    CUDA_CHECK(cudaMemcpy(res.panorama.data.data(), d_out, bytes_out, cudaMemcpyDeviceToHost));
    res.timings.d2h_transfer_ms += (s6_d2h_ms + static_cast<double>(timer.stop()));

    CUDA_CHECK(cudaFree(d_img_a));
    CUDA_CHECK(cudaFree(d_img_b));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_accum));

    res.timings.stage6_warp_blend_ms = s6_kernel_ms;
    res.timings.total_kernel_ms += s6_kernel_ms;
    res.success = true;
    res.message = "OK";
}

}  // namespace v2
