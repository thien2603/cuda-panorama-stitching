/**
 * @file v0/internal.h
 * @brief Internal stage declarations shared across V0 sequential CPU modules (Stages 1-6).
 */

#ifndef STITCH_V0_INTERNAL_H
#define STITCH_V0_INTERNAL_H

#include "versions.h"

#include <chrono>
#include <cstdint>
#include <vector>

namespace v0 {

using Clock = std::chrono::high_resolution_clock;

inline double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

template <typename T>
inline T clamp_val(T v, T lo, T hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

struct PyramidLevel {
    int w = 0;
    int h = 0;
    float scale = 1.0f;
    std::vector<uint8_t> raw;
    std::vector<uint8_t> smooth;
};

// Stage 1: Integer BT.601 grayscale + separable 7-tap Gaussian + 6-level bilinear pyramid
void build_pyramid(const ImageRGB& img, const StitchConfig& cfg,
                   std::vector<PyramidLevel>& pyr);

// Stage 2: FAST-9 gate (t=14) + Harris 5x5 + 3x3 NMS + 8x5 grid Top-K + IC orientation
void detect_keypoints(const std::vector<PyramidLevel>& pyr, const StitchConfig& cfg,
                      std::vector<Keypoint>& out_kps);

// Stage 3: 256-bit rotated BRIEF descriptors
void compute_descriptors(const std::vector<PyramidLevel>& pyr,
                         const std::vector<Keypoint>& kps,
                         const int8_t pattern[256][4],
                         std::vector<Descriptor256>& out_desc);

// Stage 4: Brute-force Hamming matching + Lowe's ratio test
void match_descriptors(const std::vector<Descriptor256>& desc_a,
                       const std::vector<Descriptor256>& desc_b,
                       const StitchConfig& cfg,
                       std::vector<Match>& out_matches);

// Stage 5: RANSAC + Hartley-normalized DLT + Levenberg-Marquardt refinement
bool estimate_homography_ransac_impl(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers, double* out_refine_ms);

// Stage 6: Canvas bounds + gain compensation + inverse bilinear warp + feathering
bool warp_and_blend(const ImageRGB& img_a, const ImageRGB& img_b,
                    const double H[9], bool enable_gain_comp, ImageRGB& out_pano);

}  // namespace v0

#endif  // STITCH_V0_INTERNAL_H
