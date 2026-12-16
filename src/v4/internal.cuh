/**
 * @file v4/internal.cuh
 * @brief V4 Pipeline & System-Level Optimization:
 *        - Persistent CachedWorkspace (DeviceBuffer<T>::reserve) for Front & Back stages,
 *          adapted from front_v1_v3.cu to eliminate per-run cudaMalloc/cudaFree overhead [R14]
 *        - Dual CUDA stream slots (slot 0 for Image A, slot 1 for Image B)
 *        - Zero-redundant-upload RGB: Stage 6 directly reuses resident d_rgb uploaded in Stage 1
 *        - Keeps all V2 (memory hierarchy) and V3 (algorithmic parallelism) kernels intact.
 */

#ifndef STITCH_V4_INTERNAL_CUH
#define STITCH_V4_INTERNAL_CUH

#include "v3/internal.cuh"

namespace v4 {

// Growing RAII GPU buffer: allocates once during warm-up and reuses across runs [R14]
template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t cap = 0;

    void reserve(size_t n) {
        if (n <= cap) return;
        if (ptr) {
            CUDA_CHECK(cudaFree(ptr));
            ptr = nullptr;
            cap = 0;
        }
        if (n > 0) {
            CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
            cap = n;
        }
    }

    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

// Per-image Front-end persistent GPU workspace (2 slots: Image A and Image B)
struct FrontSlotV4 {
    DeviceBuffer<uint8_t> d_rgb;
    DeviceBuffer<uint8_t> d_raw_flat;
    DeviceBuffer<uint8_t> d_smooth_flat;
    DeviceBuffer<float> d_blur_tmp;
    DeviceBuffer<float> d_score_map;
    DeviceBuffer<v3::LevelSpecV3> d_levels;
    DeviceBuffer<uint64_t> d_cell_keys;
    DeviceBuffer<int> d_cell_sizes;
    DeviceBuffer<int> d_level_offsets;
    DeviceBuffer<uint64_t> d_selected;
    DeviceBuffer<float> d_lx;
    DeviceBuffer<float> d_ly;
    DeviceBuffer<float> d_gauss_k;
    DeviceBuffer<int8_t> d_pattern;
    bool constants_ready = false;

    // Resident RGB identity metadata for zero-redundant-upload reuse in Stage 6
    const uint8_t* resident_host_ptr = nullptr;
    int resident_w = 0;
    int resident_h = 0;
};

// Back-end persistent GPU workspace (Stages 4, 5, 6)
struct BackWorkspaceV4 {
    // Stage 4
    DeviceBuffer<v1::GpuMatchV1> d_matches;
    DeviceBuffer<int> d_match_count;
    // Stage 5
    DeviceBuffer<float> d_ax;
    DeviceBuffer<float> d_ay;
    DeviceBuffer<float> d_bx;
    DeviceBuffer<float> d_by;
    DeviceBuffer<int> d_samples;
    DeviceBuffer<int> d_counts;
    DeviceBuffer<double> d_err_sums;
    DeviceBuffer<double> d_Hs;
    DeviceBuffer<int> d_best_count;
    DeviceBuffer<double> d_best_H;
    // Stage 6
    DeviceBuffer<uint8_t> d_fallback_a;
    DeviceBuffer<uint8_t> d_fallback_b;
    DeviceBuffer<unsigned long long> d_accum;
    DeviceBuffer<uint8_t> d_out_pano;
};

struct PipelineCacheV4 {
    FrontSlotV4 front_slots[2];
    BackWorkspaceV4 back;
    int next_slot = 0;
};

PipelineCacheV4& get_pipeline_cache();

}  // namespace v4

#endif  // STITCH_V4_INTERNAL_CUH
