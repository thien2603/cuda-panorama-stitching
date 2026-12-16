/**
 * @file v2/pipeline.cu
 * @brief V2 CUDA pipeline coordinator: builds on V1 by optimizing memory hierarchy
 *        in Stage 4 (shared-memory tiled 256-bit Hamming matching) and Stage 6
 *        (__constant__ H_inv, __shared__ block-privatized gain_comp, __ldg warp_blend).
 *        Reuses V1 Stages 1-3 and Stage 5 directly.
 */

#include "internal.cuh"

#include <vector>

void front_v2(const ImageRGB& img, const StitchConfig& cfg,
              DeviceFeatures& out, cudaStream_t /*s*/, StageTimings& t) {
    free_device_features(out);
    out.width = img.width;
    out.height = img.height;
    if (img.empty()) return;

    v1::PyramidGpuV1 pyr;
    float* d_lx = nullptr;
    float* d_ly = nullptr;
    v1::run_stage1_preproc(img, cfg, pyr, t);
    v1::run_stage2_detect(cfg, pyr, out, d_lx, d_ly, t);
    v1::run_stage3_describe(pyr, d_lx, d_ly, out, t);
    if (d_lx) CUDA_CHECK(cudaFree(d_lx));
    if (d_ly) CUDA_CHECK(cudaFree(d_ly));
    pyr.release();
}

void back_v2(const ImageRGB& img_a, const ImageRGB& img_b,
             const DeviceFeatures& fa, const DeviceFeatures& fb,
             const StitchConfig& cfg, StitchResult& res) {
    res.kp_a = fa.n;
    res.kp_b = fb.n;
    res.good_matches = 0;
    res.inliers = 0;
    res.success = false;

    std::vector<v1::GpuMatchV1> h_matches;
    v2::run_stage4_match(fa, fb, cfg, h_matches, res.timings);  // V2 optimized Stage 4
    res.good_matches = static_cast<int>(h_matches.size());

    std::vector<float> ax(h_matches.size()), ay(h_matches.size());
    std::vector<float> bx(h_matches.size()), by(h_matches.size());
    for (size_t i = 0; i < h_matches.size(); ++i) {
        ax[i] = h_matches[i].ax;
        ay[i] = h_matches[i].ay;
        bx[i] = h_matches[i].bx;
        by[i] = h_matches[i].by;
    }

    const float scaled_thresh = cfg.base_ransac_thresh * (static_cast<float>(img_a.width) / 1280.0f);
    double s5_kernel_ms = 0.0, s5_h2d_ms = 0.0, s5_d2h_ms = 0.0, s5_refine_ms = 0.0;
    const bool h_ok = v1::run_stage5_ransac(
        ax, ay, bx, by, cfg.ransac_iterations, scaled_thresh, cfg.ransac_seed,
        res.H, res.inliers,
        &s5_kernel_ms, &s5_h2d_ms, &s5_d2h_ms, &s5_refine_ms);

    res.timings.stage5_homography_ms = s5_kernel_ms + s5_refine_ms;
    res.timings.stage5_cpu_refine_ms = s5_refine_ms;
    res.timings.h2d_transfer_ms += s5_h2d_ms;
    res.timings.d2h_transfer_ms += s5_d2h_ms;
    res.timings.total_kernel_ms += s5_kernel_ms;

    v2::run_stage6_warp_blend(img_a, img_b, h_ok, cfg, res);    // V2 optimized Stage 6
}

REGISTER_FRONT_VERSION(2, front_v2)
REGISTER_BACK_VERSION(2, back_v2)
REGISTER_RANSAC_VERSION(2, v1::run_stage5_ransac)
