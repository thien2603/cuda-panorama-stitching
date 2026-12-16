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
    int num_levels = 3;
    int fast_threshold = 14;  // Negative disables FAST for the dense Harris baseline.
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
// Standard textbook constants shared by V0 CPU and CUDA V1..V4 (see references.md)
// ============================================================================
static constexpr float GAUSSIAN_SIGMA   = 1.6f;  // Lowe [R9] / Szeliski [R3]
static constexpr int   GAUSSIAN_RADIUS  = 3;     // 7-tap window (2*R + 1 = 7 >= 4*sigma) [R3]
static constexpr int   ORB_PATCH_SIZE   = 31;    // Standard ORB 31x31 patch [R8]
static constexpr int   ORB_PATCH_RADIUS = (ORB_PATCH_SIZE - 1) / 2;  // 15 px [R6, R8]
static constexpr int   BRIEF_MAX_RADIUS = ORB_PATCH_RADIUS - 1;      // 14 px (safe under rotation)

// Compute 1D normalized Gaussian kernel directly from G(t) = exp(-t^2 / (2*sigma^2)) [R3].
inline void compute_gaussian_kernel_1d(float sigma, int radius, float* out_k) {
    float sum = 0.0f;
    const float two_sigma2 = 2.0f * sigma * sigma;
    for (int t = -radius; t <= radius; ++t) {
        const float w = std::exp(-static_cast<float>(t * t) / two_sigma2);
        out_k[t + radius] = w;
        sum += w;
    }
    const int ksize = 2 * radius + 1;
    for (int i = 0; i < ksize; ++i) {
        out_k[i] /= sum;
    }
}

// Deterministic 256-pair BRIEF pattern sampled from isotropic Gaussian N(0, (S/5)^2),
// S = ORB_PATCH_SIZE = 31 (Calonder et al., ECCV 2010 [R7]), via ISO C++ std::mt19937
// and the standard Box-Muller transform [R17]. Identical across V0 CPU and GPU V1..V4.
inline void get_brief_pattern(int8_t out_pattern[256][4]) {
    std::mt19937 rng(42u);
    const double sigma = static_cast<double>(ORB_PATCH_SIZE) / 5.0;  // S / 5 [R7]
    const double two_pi = 2.0 * 3.14159265358979323846;
    const int max_r = BRIEF_MAX_RADIUS;
    const int max_r2 = max_r * max_r;

    auto next_u01 = [&rng]() -> double {
        // Uniform in (0, 1] strictly positive for std::log
        return (static_cast<double>(rng()) + 1.0) / 4294967296.0;
    };

    auto sample_point = [&](int8_t& ox, int8_t& oy) {
        while (true) {
            const double u1 = next_u01();
            const double u2 = next_u01();
            const double mag = sigma * std::sqrt(-2.0 * std::log(u1));
            const int x = static_cast<int>(std::lround(mag * std::cos(two_pi * u2)));
            const int y = static_cast<int>(std::lround(mag * std::sin(two_pi * u2)));
            if (x * x + y * y <= max_r2) {
                ox = static_cast<int8_t>(x);
                oy = static_cast<int8_t>(y);
                return;
            }
        }
    };

    for (int i = 0; i < 256; ++i) {
        int8_t x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        do {
            sample_point(x1, y1);
            sample_point(x2, y2);
        } while (x1 == x2 && y1 == y2);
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
