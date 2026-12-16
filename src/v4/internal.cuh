/**
 * @file v4/internal.cuh
 * @brief V4 System & DRAM-Traffic Optimization:
 *        - Stage 1: Fused shared-memory gray/downsample + separable Gaussian (no DRAM float tmp)
 *        - Stage 2: FAST-9 zeros score_map inline (eliminating separate cudaMemset)
 *        - Pipeline: Persistent CachedWorkspace (DeviceBuffer<T>::reserve) + resident GPU RGB
 *                    reused directly from Stage 1 in Stage 6 (zero duplicate H2D).
 */

#ifndef STITCH_V4_INTERNAL_CUH
#define STITCH_V4_INTERNAL_CUH

#include "v3/internal.cuh"

namespace v4 {

// Growing RAII GPU buffer: allocates once during warm-up and reuses across runs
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

// Resident RGB slot uploaded in Stage 1 (2 slots: Image A and Image B) for direct Stage 6 reuse
struct FrontSlotV4 {
    DeviceBuffer<uint8_t> d_rgb;
    const uint8_t* resident_host_ptr = nullptr;
    int resident_w = 0;
    int resident_h = 0;
};

// Back-end persistent GPU workspace (Stages 4, 5, 6)
struct BackWorkspaceV4 {
    // Stage 4
    DeviceBuffer<helper::GpuMatch> d_matches;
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

// Stage 1 (V4): Shared-memory fused gray/downsample + 7-tap Gaussian (zero DRAM tmp buffer)
void launch_stage1(helper::FrontWork& W, const StitchConfig& cfg, helper::PhaseEvents& ev);

// Stage 2 (V4): Coalesced score_map zeroing inside FAST-9 compaction + V3 dense Harris & warp NMS
void launch_stage2_detect(helper::FrontWork& W, const StitchConfig& cfg,
                          int num_sms, helper::PhaseEvents& ev);

}  // namespace v4

#endif  // STITCH_V4_INTERNAL_CUH
