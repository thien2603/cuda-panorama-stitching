/**
 * @file versions.h
 * @brief Unified version entry points for V0 (sequential C++) and future CUDA V1..V4.
 *
 * Authors: Group 12 — Tran Danh Thien (23127120), Thieu Quang Vinh (23127143)
 */

#ifndef STITCH_VERSIONS_H
#define STITCH_VERSIONS_H

#include "common.h"
#include <vector>

/**
 * @brief V0: Single-threaded sequential C++ baseline for all 6 stitching stages.
 */
StitchResult run_v0(const ImageRGB& img_a, const ImageRGB& img_b, const StitchConfig& cfg);

/**
 * @brief Standalone Stage-5 RANSAC + Normalized DLT solver exposed for unit testing
 *        synthetic point-correspondence correctness independently of Stages 1-4.
 */
bool estimate_homography_ransac_cpu(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers);

#endif  // STITCH_VERSIONS_H

