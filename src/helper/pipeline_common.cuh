/**
 * @file helper/pipeline_common.cuh
 * @brief Reusable Front (Stages 1-3) and Back (Stages 4-6) pipeline coordinators
 *        eliminating boilerplate duplication across V1, V2, V3, and V4.
 */

#ifndef STITCH_HELPER_PIPELINE_COMMON_CUH
#define STITCH_HELPER_PIPELINE_COMMON_CUH

#include "cuda_utils.cuh"
#include "helper/match_common.cuh"
#include "helper/pyramid.cuh"
#include "versions.h"

#include <vector>

namespace helper {

// Run Front-end Stages 1 -> 2 -> 3 on a temporary PyramidGpu and release intermediates
template <typename Stage1Fn, typename Stage2Fn, typename Stage3Fn>
inline void run_front_pipeline(const ImageRGB& img, const StitchConfig& cfg,
                               DeviceFeatures& out, StageTimings& t,
                               Stage1Fn&& run_s1, Stage2Fn&& run_s2, Stage3Fn&& run_s3) {
    free_device_features(out);
    out.width = img.width;
    out.height = img.height;
    if (img.empty()) return;

    PyramidGpu pyr;
    float* d_lx = nullptr;
    float* d_ly = nullptr;
    run_s1(img, cfg, pyr, t);
    run_s2(cfg, pyr, out, d_lx, d_ly, t);
    run_s3(pyr, d_lx, d_ly, out, t);
    if (d_lx) CUDA_CHECK(cudaFree(d_lx));
    if (d_ly) CUDA_CHECK(cudaFree(d_ly));
    pyr.release();
}

// Unpack matches, scale RANSAC reprojection threshold, run Stage 5, and accumulate timings
template <typename Stage5Fn>
inline bool run_stage5_and_record(int img_a_width,
                                  const std::vector<GpuMatch>& h_matches,
                                  const StitchConfig& cfg,
                                  StitchResult& res,
                                  Stage5Fn&& run_s5) {
    std::vector<float> ax, ay, bx, by;
    unpack_matches_to_coords(h_matches, ax, ay, bx, by);

    const float scaled_thresh =
        cfg.base_ransac_thresh * (static_cast<float>(img_a_width) / 1280.0f);
    double s5_kernel_ms = 0.0, s5_h2d_ms = 0.0, s5_d2h_ms = 0.0, s5_refine_ms = 0.0;
    const bool h_ok = run_s5(
        ax, ay, bx, by, cfg.ransac_iterations, scaled_thresh, cfg.ransac_seed,
        res.H, res.inliers,
        &s5_kernel_ms, &s5_h2d_ms, &s5_d2h_ms, &s5_refine_ms);

    res.timings.stage5_homography_ms = s5_kernel_ms + s5_refine_ms;
    res.timings.stage5_cpu_refine_ms = s5_refine_ms;
    res.timings.h2d_transfer_ms += s5_h2d_ms;
    res.timings.d2h_transfer_ms += s5_d2h_ms;
    res.timings.total_kernel_ms += s5_kernel_ms;
    return h_ok;
}

// Run Back-end Stages 4 -> 5 -> 6 with pluggable versioned stage implementations
template <typename Stage4Fn, typename Stage5Fn, typename Stage6Fn>
inline void run_back_pipeline(const ImageRGB& img_a, const ImageRGB& img_b,
                              const DeviceFeatures& fa, const DeviceFeatures& fb,
                              const StitchConfig& cfg, StitchResult& res,
                              Stage4Fn&& run_s4, Stage5Fn&& run_s5, Stage6Fn&& run_s6) {
    res.kp_a = fa.n;
    res.kp_b = fb.n;
    res.good_matches = 0;
    res.inliers = 0;
    res.success = false;

    std::vector<GpuMatch> h_matches;
    run_s4(fa, fb, cfg, h_matches, res.timings);
    res.good_matches = static_cast<int>(h_matches.size());

    const bool h_ok = run_stage5_and_record(img_a.width, h_matches, cfg, res, run_s5);
    run_s6(img_a, img_b, h_ok, cfg, res);
}

}  // namespace helper

#endif  // STITCH_HELPER_PIPELINE_COMMON_CUH
