/**
 * @file v3/internal.cuh
 * @brief V3 Algorithmic Parallelism Optimization (Stages 2 & 5 only; keeps V2 S1 & S6, V1 S3 & S4).
 *        - Stage 2: 100% on-GPU 8x5 grid Top-K via 64-bit sortable keys, per-cell Bitonic Sort
 *                   [R18], parallel binary-search rank-merge (adapted from front_v1_v3.cu),
 *                   and shared-memory canonicalize (eliminates D2H/CPU/H2D round-trip).
 *        - Stage 5: Parallel shared-memory tree reduction [R19] replacing V1 serial <<<1,1>>> scan.
 */

#ifndef STITCH_V3_INTERNAL_CUH
#define STITCH_V3_INTERNAL_CUH

#include "v2/internal.cuh"

namespace v3 {

static constexpr int GRID_X = 8;
static constexpr int GRID_Y = 5;
static constexpr int NUM_CELLS = GRID_X * GRID_Y;

// Metadata per pyramid level for GPU-side 8x5 cell bucketing & Top-K selection
struct LevelSpecV3 {
    int w;
    int h;
    int quota;
    int key_offset;
    int cell_cap;
    float scale;
    const uint8_t* raw;
    const uint8_t* smooth;
};

// Stage 2 (V3): On-GPU FAST-9 + Harris + NMS + Bitonic Sort + Parallel Rank-Merge + IC orientation
void run_stage2_detect(const StitchConfig& cfg, const v1::PyramidGpuV1& pyr,
                       DeviceFeatures& out, float*& d_lx, float*& d_ly,
                       StageTimings& t);

// Exposed launcher for V4 CachedWorkspace + Stream reuse (zero per-run cudaMalloc inside)
void launch_stage2_on_device(
    const StitchConfig& cfg,
    const std::vector<LevelSpecV3>& h_levels,
    LevelSpecV3* d_levels,
    float* d_score_map,
    uint64_t* d_cell_keys,
    int* d_cell_sizes,
    int* d_level_offsets,
    uint64_t* d_selected,
    DeviceFeatures& out,
    float* d_lx,
    float* d_ly,
    cudaStream_t stream,
    double& out_kernel_ms,
    double& out_h2d_ms,
    double& out_d2h_ms);

// Compute cell capacity and total key slots needed across all levels
void build_level_specs(const int* w, const int* h, const float* scale,
                       uint8_t* const* d_raw, uint8_t* const* d_smooth,
                       int num_levels, const StitchConfig& cfg,
                       std::vector<LevelSpecV3>& out_specs,
                       size_t& out_total_key_slots);

// Stage 5 (V3): Parallel RANSAC 4-pt DLT + __shared__ tree reduction + shared CPU DLT/LM refine
bool run_stage5_ransac(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms);

// Exposed launcher for V4 CachedWorkspace reuse (zero per-run cudaMalloc inside)
bool run_stage5_ransac_with_buffers(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    float* d_ax, float* d_ay, float* d_bx, float* d_by,
    int* d_samples, int* d_counts, double* d_err_sums, double* d_Hs,
    int* d_best_count, double* d_best_H, cudaStream_t stream,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms);

}  // namespace v3

#endif  // STITCH_V3_INTERNAL_CUH
