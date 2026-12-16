/**
 * @file v1/stage3_describe.cu
 * @brief V1 Basic CUDA — Stage 3 (Descriptor Extraction):
 *        Direct 1-thread-per-keypoint 256-bit rotated BRIEF (Calonder et al., 2010;
 *        Rublee et al., 2011) reading the sampling pattern from global memory.
 */

#include "internal.cuh"

namespace v1 {
namespace {

__global__ void rbrief_describe_v1(
    helper::PyramidMeta pyr,
    const float* __restrict__ kp_lx,
    const float* __restrict__ kp_ly,
    const float* __restrict__ kp_angle,
    const int* __restrict__ kp_level,
    const int8_t* __restrict__ pattern,
    uint32_t* __restrict__ out_desc,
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
    const float ca = static_cast<float>(cos(static_cast<double>(ang)));
    const float sa = static_cast<float>(sin(static_cast<double>(ang)));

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

            int rx1 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p0)), __fmul_rn(sa, p1))));
            int ry1 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p0)), __fmul_rn(ca, p1))));
            int rx2 = static_cast<int>(lroundf(__fsub_rn(__fadd_rn(cx, __fmul_rn(ca, p2)), __fmul_rn(sa, p3))));
            int ry2 = static_cast<int>(lroundf(__fadd_rn(__fadd_rn(cy, __fmul_rn(sa, p2)), __fmul_rn(ca, p3))));

            rx1 = helper::clamp_i(rx1, 0, w - 1);
            ry1 = helper::clamp_i(ry1, 0, h - 1);
            rx2 = helper::clamp_i(rx2, 0, w - 1);
            ry2 = helper::clamp_i(ry2, 0, h - 1);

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

void launch_stage3_on_device(const helper::PyramidMeta& meta, const float* d_lx, const float* d_ly,
                             const int8_t* d_pattern, DeviceFeatures& out,
                             cudaStream_t stream, double& out_kernel_ms) {
    out_kernel_ms = 0.0;
    if (out.n <= 0) return;

    const int block1d = 128;
    const int grid1d = helper::div_up(out.n, block1d);

    CudaTimer timer;
    timer.start(stream);
    rbrief_describe_v1<<<grid1d, block1d, 0, stream>>>(
        meta, d_lx, d_ly, out.angle, out.level,
        d_pattern, out.desc, out.n);
    CUDA_CHECK(cudaGetLastError());
    out_kernel_ms = static_cast<double>(timer.stop(stream));
}

void run_stage3_describe(const helper::PyramidGpu& pyr, const float* d_lx, const float* d_ly,
                         DeviceFeatures& out, StageTimings& t) {
    if (out.n <= 0) return;

    int8_t h_pattern[256][4];
    get_brief_pattern(h_pattern);

    int8_t* d_pattern = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pattern, 256u * 4u * sizeof(int8_t)));

    CudaTimer timer;
    timer.start();
    CUDA_CHECK(cudaMemcpy(d_pattern, &h_pattern[0][0], 256u * 4u * sizeof(int8_t), cudaMemcpyHostToDevice));
    t.h2d_transfer_ms += static_cast<double>(timer.stop());

    double s3_ms = 0.0;
    launch_stage3_on_device(pyr.make_meta(), d_lx, d_ly, d_pattern, out, nullptr, s3_ms);

    CUDA_CHECK(cudaFree(d_pattern));

    t.stage3_describe_ms += s3_ms;
    t.total_kernel_ms += s3_ms;
}

}  // namespace v1
