/**
 * @file v4/stage1_preproc.cu
 * @brief V4 Stage 1: Fused shared-memory gray/downsample + horizontal & vertical 7-tap Gaussian
 *        in a single kernel (eliminates the intermediate 4 B/pixel DRAM tmp buffer).
 */

#include "internal.cuh"

namespace v4 {

static __constant__ float ck[7];

static constexpr int FBX = 32;
static constexpr int FBY = 8;
static constexpr int FR  = 4;                                 // 256 threads, 4 output rows/thread
static constexpr int FTW = FBX + 2 * GAUSSIAN_RADIUS;         // 38 tile columns
static constexpr int FTH = FBY * FR + 2 * GAUSSIAN_RADIUS;    // 38 tile rows

__device__ __forceinline__ uint8_t gray_at(const uint8_t* __restrict__ rgb, int w, int x, int y) {
    const int b = (y * w + x) * 3;
    return static_cast<uint8_t>(helper::clamp_i(
        (77 * rgb[b] + 150 * rgb[b + 1] + 29 * rgb[b + 2] + 128) >> 8, 0, 255));
}

__device__ __forceinline__ uint8_t down_at(
    const uint8_t* __restrict__ src, int sw, int sh, int dw, int dh, int x, int y) {
    const float rx = static_cast<float>(sw) / static_cast<float>(dw);
    const float ry = static_cast<float>(sh) / static_cast<float>(dh);
    float sx = __fsub_rn(__fmul_rn(__fadd_rn(static_cast<float>(x), 0.5f), rx), 0.5f);
    float sy = __fsub_rn(__fmul_rn(__fadd_rn(static_cast<float>(y), 0.5f), ry), 0.5f);
    sx = helper::clamp_f(sx, 0.0f, static_cast<float>(sw - 1));
    sy = helper::clamp_f(sy, 0.0f, static_cast<float>(sh - 1));
    const int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
    const int x1 = (x0 + 1 < sw) ? (x0 + 1) : (sw - 1);
    const int y1 = (y0 + 1 < sh) ? (y0 + 1) : (sh - 1);
    const float fx = __fsub_rn(sx, static_cast<float>(x0));
    const float fy = __fsub_rn(sy, static_cast<float>(y0));
    const uint8_t* r0 = src + y0 * sw;
    const uint8_t* r1 = src + y1 * sw;
    const float v00 = r0[x0], v10 = r0[x1], v01 = r1[x0], v11 = r1[x1];
    const float v0 = __fadd_rn(v00, __fmul_rn(fx, __fsub_rn(v10, v00)));
    const float v1 = __fadd_rn(v01, __fmul_rn(fx, __fsub_rn(v11, v01)));
    const int iv = static_cast<int>(__fadd_rn(__fadd_rn(v0, __fmul_rn(fy, __fsub_rn(v1, v0))), 0.5f));
    return static_cast<uint8_t>(helper::clamp_i(iv, 0, 255));
}

template <bool LEVEL0>
__global__ void __launch_bounds__(FBX * FBY) stage1_fused_v4(
    const uint8_t* __restrict__ src, int sw, int sh,
    uint8_t* __restrict__ raw, uint8_t* __restrict__ smooth, int w, int h) {
    __shared__ uint8_t s_raw[FTH][FTW];   // 38 x 38 B = 1444 B
    __shared__ float s_h[FTH][FBX];       // 38 x 32 x 4 B = 4864 B

    const int tid = threadIdx.y * FBX + threadIdx.x;
    const int x0 = blockIdx.x * FBX;
    const int y0 = blockIdx.y * FBY * FR;

    // 1) Raw tile with 3-pixel halo (identical border clamping to V0)
    for (int i = tid; i < FTH * FTW; i += FBX * FBY) {
        const int ty = i / FTW, tx = i % FTW;
        const int gx = helper::clamp_i(x0 + tx - GAUSSIAN_RADIUS, 0, w - 1);
        const int gy = helper::clamp_i(y0 + ty - GAUSSIAN_RADIUS, 0, h - 1);
        s_raw[ty][tx] = LEVEL0 ? gray_at(src, w, gx, gy) : down_at(src, sw, sh, w, h, gx, gy);
    }
    __syncthreads();

    // 2) Horizontal Gaussian pass in shared memory
    for (int i = tid; i < FTH * FBX; i += FBX * FBY) {
        const int ty = i / FBX, tx = i % FBX;
        float acc = 0.0f;
#pragma unroll
        for (int t = 0; t < 2 * GAUSSIAN_RADIUS + 1; ++t) {
            acc = __fadd_rn(acc, __fmul_rn(ck[t], static_cast<float>(s_raw[ty][tx + t])));
        }
        s_h[ty][tx] = acc;
    }
    __syncthreads();

    // 3) Vertical Gaussian pass (4 rows/thread); write both raw (for Stage 2) and smooth
    const int x = x0 + threadIdx.x;
#pragma unroll
    for (int r = 0; r < FR; ++r) {
        const int ry = threadIdx.y + r * FBY;
        const int y = y0 + ry;
        if (x < w && y < h) {
            float acc = 0.0f;
#pragma unroll
            for (int t = 0; t < 2 * GAUSSIAN_RADIUS + 1; ++t) {
                acc = __fadd_rn(acc, __fmul_rn(ck[t], s_h[ry + t][threadIdx.x]));
            }
            const int iv = static_cast<int>(__fadd_rn(acc, 0.5f));
            smooth[y * w + x] = static_cast<uint8_t>(helper::clamp_i(iv, 0, 255));
            raw[y * w + x] = s_raw[ry + GAUSSIAN_RADIUS][threadIdx.x + GAUSSIAN_RADIUS];
        }
    }
}

void launch_stage1(helper::FrontWork& W, const StitchConfig&, helper::PhaseEvents& ev) {
    static bool ck_ready = false;
    if (!ck_ready) {
        CUDA_CHECK(cudaMemcpyToSymbol(ck, GAUSSIAN_K7, sizeof(GAUSSIAN_K7)));
        ck_ready = true;
    }

    for (int l = 0; l < W.num_levels; ++l) {
        const dim3 grid(helper::div_up(W.w[l], FBX), helper::div_up(W.h[l], FBY * FR));
        if (l == 0) {
            stage1_fused_v4<true><<<grid, dim3(FBX, FBY)>>>(
                W.rgb, W.w[0], W.h[0], W.raw[0], W.smooth[0], W.w[0], W.h[0]);
        } else {
            stage1_fused_v4<false><<<grid, dim3(FBX, FBY)>>>(
                W.smooth[l - 1], W.w[l - 1], W.h[l - 1], W.raw[l], W.smooth[l], W.w[l], W.h[l]);
        }
        ev.mark(helper::PH_S1FUSED);
    }
}

}  // namespace v4
