/**
 * @file common.h
 * @brief Shared data structures, pipeline configuration, ORB sampling pattern,
 *        homography math utilities, and timing result structs for V0 and CUDA V1-V4.
 *
 * Authors: Group 12 — Tran Danh Thien (23127120), Thieu Quang Vinh (23127143)
 * External references:
 *   - Rublee et al., "ORB: an efficient alternative to SIFT or SURF", ICCV 2011.
 *   - Hartley & Zisserman, "Multiple View Geometry in Computer Vision" (Normalized DLT).
 */

#ifndef STITCH_COMMON_H
#define STITCH_COMMON_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct ImageRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;  // packed RGB, size = width * height * 3

    bool empty() const { return width <= 0 || height <= 0 || data.empty(); }
    size_t num_pixels() const {
        return static_cast<size_t>(width) * static_cast<size_t>(height);
    }
};

struct Keypoint {
    float x = 0.0f;       // x in base image coordinates
    float y = 0.0f;       // y in base image coordinates
    float lx = 0.0f;      // x in pyramid level coordinates
    float ly = 0.0f;      // y in pyramid level coordinates
    float score = 0.0f;   // Harris corner score
    float angle = 0.0f;   // orientation in radians (intensity centroid)
    int level = 0;        // pyramid octave/level index
};

struct Descriptor256 {
    uint32_t words[8];
};

struct Match {
    int idx_a = -1;
    int idx_b = -1;
    int dist = 256;
};

struct StitchConfig {
    int num_levels = 6;
    float scale_factor = 1.2f;
    int fast_threshold = 14;
    int max_keypoints = 4000;
    int border_margin = 18;
    float harris_k = 0.04f;
    float ratio_threshold = 0.78f;
    int max_hamming_dist = 80;
    int ransac_iterations = 2000;
    float base_ransac_thresh = 4.0f;  // at 1280px width; scaled linearly with W_A
    uint32_t ransac_seed = 42u;
    bool enable_gain_comp = true;
};

struct StageTimings {
    double stage1_preproc_ms = 0.0;
    double stage2_detect_ms = 0.0;
    double stage3_describe_ms = 0.0;
    double stage4_match_ms = 0.0;
    double stage5_homography_ms = 0.0;
    double stage6_warp_blend_ms = 0.0;
    double h2d_transfer_ms = 0.0;
    double d2h_transfer_ms = 0.0;
    double total_compute_ms = 0.0;
    double end_to_end_ms = 0.0;
};

struct StitchResult {
    ImageRGB panorama;
    double H[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // maps Image B -> Image A
    int kp_a = 0;
    int kp_b = 0;
    int good_matches = 0;
    int inliers = 0;
    bool success = false;
    std::string message;
    StageTimings timings;
};

// Deterministic 256-pair rotated BRIEF pattern in [-14, 14] x [-14, 14].
// Identical table used by V0 CPU and CUDA __constant__ memory in V1-V4.
inline void get_brief_pattern(int8_t out_pattern[256][4]) {
    // Deterministic Xorshift32 + Box-Muller-like bounded integer sampling
    // centered inside patch radius 14 (well within border_margin=18).
    uint32_t state = 0x5EED1234u;
    auto next_u32 = [&state]() -> uint32_t {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    auto sample_coord = [&next_u32]() -> int8_t {
        // Sum of 3 centered uniform steps approximates Gaussian inside [-14, 14]
        int s = 0;
        for (int k = 0; k < 3; ++k) {
            int v = static_cast<int>(next_u32() % 11u) - 5;  // [-5, +5]
            s += v;
        }
        if (s < -14) s = -14;
        if (s > 14) s = 14;
        return static_cast<int8_t>(s);
    };
    auto sample_point = [&sample_coord](int8_t& ox, int8_t& oy) {
        do {
            ox = sample_coord();
            oy = sample_coord();
        } while (static_cast<int>(ox) * ox + static_cast<int>(oy) * oy > 196);
    };
    for (int i = 0; i < 256; ++i) {
        int8_t x1, y1, x2, y2;
        sample_point(x1, y1);
        sample_point(x2, y2);
        // Ensure pair points are distinct
        if (x1 == x2 && y1 == y2) {
            x2 = static_cast<int8_t>((x1 >= 0) ? x1 - 3 : x1 + 3);
        }
        out_pattern[i][0] = x1;
        out_pattern[i][1] = y1;
        out_pattern[i][2] = x2;
        out_pattern[i][3] = y2;
    }
}

inline bool invert_3x3(const double H[9], double Hinv[9]) {
    double a00 = H[0], a01 = H[1], a02 = H[2];
    double a10 = H[3], a11 = H[4], a12 = H[5];
    double a20 = H[6], a21 = H[7], a22 = H[8];

    double c00 = a11 * a22 - a12 * a21;
    double c01 = a02 * a21 - a01 * a22;
    double c02 = a01 * a12 - a02 * a11;
    double c10 = a12 * a20 - a10 * a22;
    double c11 = a00 * a22 - a02 * a20;
    double c12 = a02 * a10 - a00 * a12;
    double c20 = a10 * a21 - a11 * a20;
    double c21 = a01 * a20 - a00 * a21;
    double c22 = a00 * a11 - a01 * a10;

    double det = a00 * c00 + a01 * c10 + a02 * c20;
    if (std::fabs(det) < 1e-14) return false;
    double inv_det = 1.0 / det;
    Hinv[0] = c00 * inv_det; Hinv[1] = c01 * inv_det; Hinv[2] = c02 * inv_det;
    Hinv[3] = c10 * inv_det; Hinv[4] = c11 * inv_det; Hinv[5] = c12 * inv_det;
    Hinv[6] = c20 * inv_det; Hinv[7] = c21 * inv_det; Hinv[8] = c22 * inv_det;
    return true;
}

inline void project_point(const double H[9], double x, double y, double& ox, double& oy, double& ow) {
    ow = H[6] * x + H[7] * y + H[8];
    ox = (H[0] * x + H[1] * y + H[2]) / ow;
    oy = (H[3] * x + H[4] * y + H[5]) / ow;
}

#endif  // STITCH_COMMON_H
