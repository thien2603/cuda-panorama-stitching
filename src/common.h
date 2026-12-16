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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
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

// Output of Stages 1-3 for ONE image on host (used for V0, dumping, and verification).
// Always sorted canonically by (level asc, score desc, y asc, x asc) per D4.
struct FeatureSet {
    int width = 0;
    int height = 0;
    std::vector<Keypoint>      kps;
    std::vector<Descriptor256> descs;  // descs[i] corresponds to kps[i]

    bool empty() const { return kps.empty(); }
    size_t size() const { return kps.size(); }
};

// Same feature set stored on GPU in Structure-of-Arrays (SoA) layout for coalesced access.
struct DeviceFeatures {
    int n = 0;
    int width = 0;
    int height = 0;
    float*    x     = nullptr;  // base-image x coords
    float*    y     = nullptr;  // base-image y coords
    float*    score = nullptr;  // Harris corner score
    float*    angle = nullptr;  // orientation in radians
    int*      level = nullptr;  // pyramid level index
    uint32_t* desc  = nullptr;  // n * 8 uint32_t words
};

// Canonical deterministic ordering of (kps, descs) shared across V0 and GPU V1..V4 (D4).
inline void sort_feature_set(FeatureSet& fs) {
    const size_t n = fs.kps.size();
    if (n <= 1 || fs.descs.size() != n) return;
    std::vector<size_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
        const Keypoint& ka = fs.kps[a];
        const Keypoint& kb = fs.kps[b];
        if (ka.level != kb.level) return ka.level < kb.level;
        if (ka.score != kb.score) return ka.score > kb.score;
        if (ka.y != kb.y) return ka.y < kb.y;
        return ka.x < kb.x;
    });
    std::vector<Keypoint> sorted_kps(n);
    std::vector<Descriptor256> sorted_descs(n);
    for (size_t i = 0; i < n; ++i) {
        sorted_kps[i] = fs.kps[perm[i]];
        sorted_descs[i] = fs.descs[perm[i]];
    }
    fs.kps.swap(sorted_kps);
    fs.descs.swap(sorted_descs);
}

struct StitchConfig {
    int num_levels = 6;
    int fast_threshold = 14;  // FAST-9 corner threshold
    float scale_factor = 1.2f;
    int max_keypoints = 4000;
    int border_margin = 18;
    float harris_k = 0.04f;
    float ratio_threshold = 0.78f;
    int max_hamming_dist = 80;
    int ransac_iterations = 2000;
    float base_ransac_thresh = 4.0f;  // at 1280px width; scaled linearly with W_A
    uint32_t ransac_seed = 42u;
    bool enable_gain_comp = true;
    int front_bx = 32;
    int front_by = 4;
};

enum FrontKernelIdx {
    FK_GRAY = 0,
    FK_DOWN,
    FK_BLUR_H,
    FK_BLUR_V,
    FK_S1FUSED,
    FK_DETECT,
    FK_MEMSET,
    FK_FAST_A,
    FK_HARRIS_B,
    FK_NMS,
    FK_TOPK,
    FK_ORIENT,
    FK_DESC,
    FK_COUNT
};

struct StageTimings {
    double stage1_preproc_ms = 0.0;
    double stage2_detect_ms = 0.0;
    double stage3_describe_ms = 0.0;
    double stage4_match_ms = 0.0;
    double stage5_homography_ms = 0.0;
    double stage5_cpu_refine_ms = 0.0;  // CPU DLT+LM tail inside Stage 5 (trade-off analysis)
    double stage6_warp_blend_ms = 0.0;
    double h2d_transfer_ms = 0.0;
    double d2h_transfer_ms = 0.0;
    double total_kernel_ms = 0.0;       // GPU kernel-only time (0.0 for V0 CPU)
    double total_compute_ms = 0.0;
    double end_to_end_ms = 0.0;
    double front_k_ms[FK_COUNT] = {0.0};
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

// ============================================================================
// Standard textbook constants shared by V0 CPU and CUDA V1..V4
// ============================================================================
static constexpr float GAUSSIAN_SIGMA   = 1.6f;  // Lowe (2004) / Szeliski (2022)
static constexpr int   GAUSSIAN_RADIUS  = 3;     // 7-tap window (2*R + 1 = 7 >= 4*sigma)
static constexpr int   ORB_PATCH_SIZE   = 31;    // Standard ORB 31x31 patch (Rublee et al., 2011)
static constexpr int   ORB_PATCH_RADIUS = (ORB_PATCH_SIZE - 1) / 2;  // 15 px
static constexpr int   BRIEF_MAX_RADIUS = ORB_PATCH_RADIUS - 1;      // 14 px (safe under rotation)

// Normalized 7-tap Gaussian weights for sigma = 1.6 (sum = 1.0)
static constexpr float GAUSSIAN_K7[7] = {
    0.032946f, 0.097782f, 0.196550f, 0.245444f, 0.196550f, 0.097782f, 0.032946f
};

// Deterministic 256-pair rotated-BRIEF pattern (Xorshift32, seed 0x5EED1234)
// centered inside radius 14 (well within border_margin = 18).
inline void get_brief_pattern(int8_t out_pattern[256][4]) {
    uint32_t state = 0x5EED1234u;
    auto next_u32 = [&state]() -> uint32_t {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    auto sample_coord = [&next_u32]() -> int8_t {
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
