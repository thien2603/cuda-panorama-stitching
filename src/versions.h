/**
 * @file versions.h
 * @brief Unified M0 interface contract for Front-end (Stages 1-3) and Back-end (Stages 4-6)
 *        across V0 (sequential C++) and CUDA versions V1..V4.
 *
 * Authors: Group 12 — Tran Danh Thien (23127120), Thieu Quang Vinh (23127143)
 */

#ifndef STITCH_VERSIONS_H
#define STITCH_VERSIONS_H

#include "common.h"
#include "cuda_utils.cuh"

#include <cstring>
#include <string>
#include <vector>

#ifndef __CUDACC__
typedef void* cudaStream_t;
#endif

// ============================================================================
// V0 Sequential C++11 Entry Points (src/v0_orb_stitch.cpp)
// ============================================================================

/**
 * @brief V0 Front-end (Stages 1-3): extracts canonical sorted FeatureSet for one image.
 *        Accumulates stage1..stage3 timings into `t`.
 */
void front_v0(const ImageRGB& img, const StitchConfig& cfg,
              FeatureSet& out, StageTimings& t);

/**
 * @brief V0 Back-end (Stages 4-6): matches fa/fb, estimates H, warps & blends.
 *        Populates stage4..stage6 timings and output panorama/H inside `res`.
 */
void back_v0(const ImageRGB& img_a, const ImageRGB& img_b,
             const FeatureSet& fa, const FeatureSet& fb,
             const StitchConfig& cfg, StitchResult& res);

/**
 * @brief V0 Full Sequential Pipeline: calls front_v0(A), front_v0(B), back_v0(...).
 */
StitchResult run_v0(const ImageRGB& img_a, const ImageRGB& img_b, const StitchConfig& cfg);

/**
 * @brief Standalone Stage-5 RANSAC + Normalized DLT + LM solver exposed for unit testing
 *        synthetic point-correspondence correctness independently of Stages 1-4.
 */
bool estimate_homography_ransac_cpu(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers);

/**
 * @brief Shared Stage-5 CPU refinement tail (D5): collects inliers of best_H,
 *        recomputes Hartley-normalized all-inlier 9x9 Jacobi DLT, and polishes
 *        with 15-step Levenberg-Marquardt. Used identically by V0 and V1..V4.
 */
bool refine_homography_inliers_cpu(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    const double best_H[9], float reproj_thresh, int best_count,
    double out_H[9], int& out_inliers, double* out_refine_ms = nullptr);

// ============================================================================
// Binary .feat Serialization (TODO.md 0.3)
// Format: {char magic[4]="FEAT", int32 n, int32 width, int32 height}
//         + n * Keypoint (28 bytes each) + n * Descriptor256 (32 bytes each)
// ============================================================================

bool save_feature_set(const std::string& path, const FeatureSet& fs);
bool load_feature_set(const std::string& path, FeatureSet& fs);

// ============================================================================
// Host <-> Device FeatureSet Transfers (SoA <-> AoS)
// ============================================================================

inline void free_device_features(DeviceFeatures& d) {
#ifdef __CUDACC__
    if (d.x)     CUDA_CHECK(cudaFree(d.x));
    if (d.y)     CUDA_CHECK(cudaFree(d.y));
    if (d.score) CUDA_CHECK(cudaFree(d.score));
    if (d.angle) CUDA_CHECK(cudaFree(d.angle));
    if (d.level) CUDA_CHECK(cudaFree(d.level));
    if (d.desc)  CUDA_CHECK(cudaFree(d.desc));
#else
    delete[] d.x;
    delete[] d.y;
    delete[] d.score;
    delete[] d.angle;
    delete[] d.level;
    delete[] d.desc;
#endif
    d.n = 0;
    d.width = 0;
    d.height = 0;
    d.x = nullptr;
    d.y = nullptr;
    d.score = nullptr;
    d.angle = nullptr;
    d.level = nullptr;
    d.desc = nullptr;
}

inline void upload_features(const FeatureSet& h, DeviceFeatures& d, double* out_h2d_ms = nullptr) {
    free_device_features(d);
    const int n = static_cast<int>(h.kps.size());
    d.n = n;
    d.width = h.width;
    d.height = h.height;
    if (n <= 0) {
        if (out_h2d_ms) *out_h2d_ms = 0.0;
        return;
    }

    std::vector<float> hx(n), hy(n), hscore(n), hangle(n);
    std::vector<int> hlevel(n);
    std::vector<uint32_t> hdesc(static_cast<size_t>(n) * 8);
    for (int i = 0; i < n; ++i) {
        hx[i] = h.kps[i].x;
        hy[i] = h.kps[i].y;
        hscore[i] = h.kps[i].score;
        hangle[i] = h.kps[i].angle;
        hlevel[i] = h.kps[i].level;
        std::memcpy(&hdesc[static_cast<size_t>(i) * 8], h.descs[i].words, 8 * sizeof(uint32_t));
    }

#ifdef __CUDACC__
    CUDA_CHECK(cudaMalloc(&d.x,     static_cast<size_t>(n) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d.y,     static_cast<size_t>(n) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d.score, static_cast<size_t>(n) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d.angle, static_cast<size_t>(n) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d.level, static_cast<size_t>(n) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d.desc,  static_cast<size_t>(n) * 8 * sizeof(uint32_t)));

    CudaTimer timer;
    timer.start();
    CUDA_CHECK(cudaMemcpy(d.x,     hx.data(),     static_cast<size_t>(n) * sizeof(float),        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.y,     hy.data(),     static_cast<size_t>(n) * sizeof(float),        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.score, hscore.data(), static_cast<size_t>(n) * sizeof(float),        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.angle, hangle.data(), static_cast<size_t>(n) * sizeof(float),        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.level, hlevel.data(), static_cast<size_t>(n) * sizeof(int),          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.desc,  hdesc.data(),  static_cast<size_t>(n) * 8 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    double ms = static_cast<double>(timer.stop());
    if (out_h2d_ms) *out_h2d_ms = ms;
#else
    // Host-only SoA mirror so AoS <-> SoA conversions can be unit-tested without nvcc.
    d.x = new float[n];
    d.y = new float[n];
    d.score = new float[n];
    d.angle = new float[n];
    d.level = new int[n];
    d.desc = new uint32_t[static_cast<size_t>(n) * 8];
    std::memcpy(d.x,     hx.data(),     static_cast<size_t>(n) * sizeof(float));
    std::memcpy(d.y,     hy.data(),     static_cast<size_t>(n) * sizeof(float));
    std::memcpy(d.score, hscore.data(), static_cast<size_t>(n) * sizeof(float));
    std::memcpy(d.angle, hangle.data(), static_cast<size_t>(n) * sizeof(float));
    std::memcpy(d.level, hlevel.data(), static_cast<size_t>(n) * sizeof(int));
    std::memcpy(d.desc,  hdesc.data(),  static_cast<size_t>(n) * 8 * sizeof(uint32_t));
    if (out_h2d_ms) *out_h2d_ms = 0.0;
#endif
}

inline void download_features(const DeviceFeatures& d, FeatureSet& h, double* out_d2h_ms = nullptr,
                              const StitchConfig& cfg = StitchConfig{}) {
    h.width = d.width;
    h.height = d.height;
    const int n = d.n;
    h.kps.resize(static_cast<size_t>(n > 0 ? n : 0));
    h.descs.resize(static_cast<size_t>(n > 0 ? n : 0));
    if (n <= 0) {
        if (out_d2h_ms) *out_d2h_ms = 0.0;
        return;
    }

    std::vector<float> hx(n), hy(n), hscore(n), hangle(n);
    std::vector<int> hlevel(n);
    std::vector<uint32_t> hdesc(static_cast<size_t>(n) * 8);

#ifdef __CUDACC__
    CudaTimer timer;
    timer.start();
    CUDA_CHECK(cudaMemcpy(hx.data(),     d.x,     static_cast<size_t>(n) * sizeof(float),        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy.data(),     d.y,     static_cast<size_t>(n) * sizeof(float),        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hscore.data(), d.score, static_cast<size_t>(n) * sizeof(float),        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hangle.data(), d.angle, static_cast<size_t>(n) * sizeof(float),        cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hlevel.data(), d.level, static_cast<size_t>(n) * sizeof(int),          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hdesc.data(),  d.desc,  static_cast<size_t>(n) * 8 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    double ms = static_cast<double>(timer.stop());
    if (out_d2h_ms) *out_d2h_ms = ms;
#else
    std::memcpy(hx.data(),     d.x,     static_cast<size_t>(n) * sizeof(float));
    std::memcpy(hy.data(),     d.y,     static_cast<size_t>(n) * sizeof(float));
    std::memcpy(hscore.data(), d.score, static_cast<size_t>(n) * sizeof(float));
    std::memcpy(hangle.data(), d.angle, static_cast<size_t>(n) * sizeof(float));
    std::memcpy(hlevel.data(), d.level, static_cast<size_t>(n) * sizeof(int));
    std::memcpy(hdesc.data(),  d.desc,  static_cast<size_t>(n) * 8 * sizeof(uint32_t));
    if (out_d2h_ms) *out_d2h_ms = 0.0;
#endif

    // DeviceFeatures stores base coordinates only. Restore integer pyramid
    // coordinates for .feat dumps using the same rounded widths as V0.
    std::vector<float> scales(cfg.num_levels, 1.0f);
    double inverse = 1.0;
    for (int l = 1; l < cfg.num_levels; ++l) {
        inverse /= cfg.scale_factor;
        int w = std::max(64, int(std::round(d.width * inverse)));
        scales[l] = float(d.width) / w;
    }
    for (int i = 0; i < n; ++i) {
        Keypoint kp;
        kp.x = hx[i];
        kp.y = hy[i];
        kp.lx = std::round(hx[i] / scales.at(hlevel[i]));
        kp.ly = std::round(hy[i] / scales.at(hlevel[i]));
        kp.score = hscore[i];
        kp.angle = hangle[i];
        kp.level = hlevel[i];
        h.kps[i] = kp;
        std::memcpy(h.descs[i].words, &hdesc[static_cast<size_t>(i) * 8], 8 * sizeof(uint32_t));
    }
}

// ============================================================================
// GPU Front-end / Back-end Plugin Registry for V1..V4
// Allows Person 1 (src/front_vN.cu) and Person 2 (src/back_vN.cu) to compile
// and test independently without link-time coupling or edits to main.cu.
// ============================================================================

typedef void (*FrontGpuFn)(const ImageRGB& img, const StitchConfig& cfg,
                           DeviceFeatures& out, cudaStream_t s, StageTimings& t);

typedef void (*BackGpuFn)(const ImageRGB& img_a, const ImageRGB& img_b,
                          const DeviceFeatures& fa, const DeviceFeatures& fb,
                          const StitchConfig& cfg, StitchResult& res);

typedef bool (*RansacGpuFn)(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms);

static const int MAX_STITCH_VERSIONS = 8;

inline FrontGpuFn* front_gpu_table() {
    static FrontGpuFn tbl[MAX_STITCH_VERSIONS] = {nullptr};
    return tbl;
}

inline BackGpuFn* back_gpu_table() {
    static BackGpuFn tbl[MAX_STITCH_VERSIONS] = {nullptr};
    return tbl;
}

inline RansacGpuFn* ransac_gpu_table() {
    static RansacGpuFn tbl[MAX_STITCH_VERSIONS] = {nullptr};
    return tbl;
}

inline bool register_front_gpu(int ver, FrontGpuFn fn) {
    if (ver >= 1 && ver < MAX_STITCH_VERSIONS) {
        front_gpu_table()[ver] = fn;
        return true;
    }
    return false;
}

inline bool register_back_gpu(int ver, BackGpuFn fn) {
    if (ver >= 1 && ver < MAX_STITCH_VERSIONS) {
        back_gpu_table()[ver] = fn;
        return true;
    }
    return false;
}

inline bool register_ransac_gpu(int ver, RansacGpuFn fn) {
    if (ver >= 1 && ver < MAX_STITCH_VERSIONS) {
        ransac_gpu_table()[ver] = fn;
        return true;
    }
    return false;
}

inline FrontGpuFn get_front_gpu(int ver) {
    return (ver >= 1 && ver < MAX_STITCH_VERSIONS) ? front_gpu_table()[ver] : nullptr;
}

inline BackGpuFn get_back_gpu(int ver) {
    return (ver >= 1 && ver < MAX_STITCH_VERSIONS) ? back_gpu_table()[ver] : nullptr;
}

inline RansacGpuFn get_ransac_gpu(int ver) {
    return (ver >= 1 && ver < MAX_STITCH_VERSIONS) ? ransac_gpu_table()[ver] : nullptr;
}

#define REGISTER_FRONT_VERSION(ver, fn) \
    namespace { struct StitchRegFrontV##ver { StitchRegFrontV##ver() { register_front_gpu(ver, fn); } } stitch_reg_front_v##ver##_inst_; }

#define REGISTER_BACK_VERSION(ver, fn) \
    namespace { struct StitchRegBackV##ver { StitchRegBackV##ver() { register_back_gpu(ver, fn); } } stitch_reg_back_v##ver##_inst_; }

#define REGISTER_RANSAC_VERSION(ver, fn) \
    namespace { struct StitchRegRansacV##ver { StitchRegRansacV##ver() { register_ransac_gpu(ver, fn); } } stitch_reg_ransac_v##ver##_inst_; }

#endif  // STITCH_VERSIONS_H
