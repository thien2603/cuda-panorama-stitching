/**
 * @file helper/front_workspace.cuh
 * @brief Shared GPU workspace, CUDA event phase timer, and Stage 1-3 runner
 *        reused cleanly by V1, V2, V3, and V4 pipelines (zero code duplication).
 */

#ifndef STITCH_HELPER_FRONT_WORKSPACE_CUH
#define STITCH_HELPER_FRONT_WORKSPACE_CUH

#include "common.h"
#include "cuda_utils.cuh"
#include "helper/keypoint_device.cuh"
#include "helper/pyramid.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace helper {

enum FrontPhase {
    PH_GRAY = FK_GRAY,
    PH_DOWN = FK_DOWN,
    PH_BLUR_H = FK_BLUR_H,
    PH_BLUR_V = FK_BLUR_V,
    PH_S1FUSED = FK_S1FUSED,
    PH_DETECT = FK_DETECT,
    PH_MEMSET = FK_MEMSET,
    PH_FAST_A = FK_FAST_A,
    PH_HARRIS_B = FK_HARRIS_B,
    PH_NMS = FK_NMS,
    PH_TOPK = FK_TOPK,
    PH_ORIENT = FK_ORIENT,
    PH_DESC = FK_DESC,
    PH_H2D = FK_COUNT,
    PH_D2H,
    PH_COUNT
};

struct PhaseEvents {
    cudaEvent_t e[96];
    int tag[96];
    int cnt = 0;

    PhaseEvents() {
        for (auto& ev : e) CUDA_CHECK(cudaEventCreate(&ev));
    }
    void begin() {
        cnt = 0;
        CUDA_CHECK(cudaEventRecord(e[0]));
    }
    void mark(int phase) {
        tag[++cnt] = phase;
        CUDA_CHECK(cudaEventRecord(e[cnt]));
    }
    void finish(double out_ms[PH_COUNT]) {
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventSynchronize(e[cnt]));
        for (int i = 1; i <= cnt; ++i) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e[i - 1], e[i]));
            out_ms[tag[i]] += static_cast<double>(ms);
        }
        cnt = 0;
    }
};

template <typename T>
inline T* dalloc_padded(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T) + 64u));
    return p;
}

// Persistent GPU buffers for one image across Stages 1-3 (2 slots: Image A and Image B)
struct FrontWork {
    bool ready = false;
    int img_w = 0;
    int img_h = 0;
    int num_levels = 0;
    int max_kps = 0;
    int w[MAX_PYR_LEVELS] = {0};
    int h[MAX_PYR_LEVELS] = {0};
    float scale[MAX_PYR_LEVELS] = {1.0f};
    uint8_t* rgb = nullptr;
    uint8_t* rgb_own = nullptr;
    uint8_t* raw[MAX_PYR_LEVELS] = {nullptr};
    uint8_t* smooth[MAX_PYR_LEVELS] = {nullptr};
    float* tmp = nullptr;
    float* score = nullptr;
    float* weights = nullptr;
    float* lx = nullptr;
    float* ly = nullptr;
    int8_t* pat = nullptr;
    uint64_t* keys = nullptr;
    uint64_t* sel = nullptr;
    int* counts = nullptr;
    int* off = nullptr;
    int* ncand = nullptr;
    uint32_t* cand = nullptr;
    LevelSpec* lv = nullptr;
    std::vector<LevelSpec> specs;
    PyramidMeta meta{};
    DeviceFeatures f;
    int quota0 = 0;
    int n = 0;
    size_t px0 = 0;

    void release() {
        void* ps[] = {rgb_own, tmp, score, weights, lx, ly, pat,
                      keys, sel, counts, off, ncand, cand, lv};
        for (void* p : ps) {
            if (p) cudaFree(p);
        }
        for (int l = 0; l < num_levels; ++l) {
            if (raw[l]) cudaFree(raw[l]);
            if (smooth[l]) cudaFree(smooth[l]);
            raw[l] = smooth[l] = nullptr;
        }
        rgb = rgb_own = nullptr;
        ready = false;
    }
};

inline void setup_front_work(FrontWork& W, int img_w, int img_h, const StitchConfig& cfg) {
    if (W.ready) W.release();
    W.img_w = img_w;
    W.img_h = img_h;
    W.max_kps = cfg.max_keypoints;

    compute_pyramid_geometry(img_w, img_h, cfg, W.num_levels, W.w, W.h, W.scale);
    const int L = W.num_levels;
    for (int l = 0; l < L; ++l) {
        const size_t px = static_cast<size_t>(W.w[l]) * static_cast<size_t>(W.h[l]);
        W.raw[l] = dalloc_padded<uint8_t>(px);
        W.smooth[l] = dalloc_padded<uint8_t>(px);
    }
    W.meta = make_pyramid_meta(W.smooth, W.w, W.h, L);
    W.px0 = static_cast<size_t>(W.w[0]) * static_cast<size_t>(W.h[0]);

    size_t total_keys = 0;
    build_level_specs(W.w, W.h, W.scale, W.raw, W.smooth, L, cfg, W.specs, total_keys);
    W.quota0 = W.specs[0].quota;

    W.lv = dalloc_padded<LevelSpec>(static_cast<size_t>(L));
    CUDA_CHECK(cudaMemcpy(W.lv, W.specs.data(),
                          static_cast<size_t>(L) * sizeof(LevelSpec), cudaMemcpyHostToDevice));
    W.rgb_own = dalloc_padded<uint8_t>(W.px0 * 3u);
    W.tmp = dalloc_padded<float>(W.px0);
    W.score = dalloc_padded<float>(W.px0);
    W.weights = dalloc_padded<float>(7u);
    CUDA_CHECK(cudaMemcpy(W.weights, GAUSSIAN_K7, sizeof(GAUSSIAN_K7), cudaMemcpyHostToDevice));

    int8_t pat[256][4];
    get_brief_pattern(pat);
    W.pat = dalloc_padded<int8_t>(1024u);
    CUDA_CHECK(cudaMemcpy(W.pat, &pat[0][0], 1024u, cudaMemcpyHostToDevice));

    W.keys = dalloc_padded<uint64_t>(total_keys);
    W.sel = dalloc_padded<uint64_t>(static_cast<size_t>(W.max_kps));
    W.counts = dalloc_padded<int>(static_cast<size_t>(L * NUM_CELLS));
    W.off = dalloc_padded<int>(static_cast<size_t>(L + 1));
    W.ncand = dalloc_padded<int>(static_cast<size_t>(L));
    W.cand = dalloc_padded<uint32_t>(W.px0);
    W.lx = dalloc_padded<float>(static_cast<size_t>(W.max_kps));
    W.ly = dalloc_padded<float>(static_cast<size_t>(W.max_kps));
    W.ready = true;
}

struct FrontSlot {
    const uint8_t* host = nullptr;
    FrontWork work;
};

struct FrontRuntime {
    FrontSlot slots[2];
    int next_slot = 0;
    PhaseEvents* ev = nullptr;
    int num_sms = 0;
};

inline FrontRuntime& get_front_runtime() {
    static FrontRuntime rt;
    if (!rt.ev) {
        rt.ev = new PhaseEvents();
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        rt.num_sms = p.multiProcessorCount;
    }
    return rt;
}

// Generic Stage 1-3 orchestrator used by V1, V2, V3, and V4 front-ends
template <typename Stage1Fn, typename Stage2DetectFn, typename Stage2TopkFn, typename Stage3Fn>
inline void run_front_pipeline(
    const ImageRGB& img, const StitchConfig& cfg,
    DeviceFeatures& out, StageTimings& t, uint8_t* d_rgb_external,
    Stage1Fn stage1_fn, Stage2DetectFn stage2_detect_fn,
    Stage2TopkFn stage2_topk_fn, Stage3Fn stage3_fn) {
    free_device_features(out);
    out.width = img.width;
    out.height = img.height;
    if (img.empty()) return;

    FrontRuntime& rt = get_front_runtime();
    FrontSlot* s = (rt.slots[0].host == img.data.data()) ? &rt.slots[0]
                 : (rt.slots[1].host == img.data.data()) ? &rt.slots[1] : nullptr;
    if (!s) {
        s = &rt.slots[rt.next_slot];
        rt.next_slot ^= 1;
        s->host = img.data.data();
    }

    FrontWork& W = s->work;
    if (!W.ready || W.img_w != img.width || W.img_h != img.height ||
        W.num_levels != cfg.num_levels || W.max_kps != cfg.max_keypoints) {
        setup_front_work(W, img.width, img.height, cfg);
    }

    alloc_device_features(out, static_cast<size_t>(cfg.max_keypoints));
    W.f = out;
    W.rgb = d_rgb_external ? d_rgb_external : W.rgb_own;

    double ph[PH_COUNT] = {0.0};
    PhaseEvents& ev = *rt.ev;

    ev.begin();
    CUDA_CHECK(cudaMemcpy(W.rgb, img.data.data(), W.px0 * 3u, cudaMemcpyHostToDevice));
    ev.mark(PH_H2D);
    CUDA_CHECK(cudaMemsetAsync(W.counts, 0, sizeof(int) * static_cast<size_t>(W.num_levels * NUM_CELLS)));
    CUDA_CHECK(cudaMemsetAsync(W.ncand, 0, sizeof(int) * static_cast<size_t>(W.num_levels)));
    ev.mark(PH_MEMSET);

    stage1_fn(W, cfg, ev);
    stage2_detect_fn(W, cfg, rt.num_sms, ev);
    stage2_topk_fn(W, cfg, ev);
    stage3_fn(W, cfg, ev, ph);

    ev.finish(ph);
    out.n = W.n;

    const double s1 = ph[PH_GRAY] + ph[PH_DOWN] + ph[PH_BLUR_H] + ph[PH_BLUR_V] + ph[PH_S1FUSED];
    const double s2 = ph[PH_DETECT] + ph[PH_MEMSET] + ph[PH_FAST_A] + ph[PH_HARRIS_B] +
                      ph[PH_NMS] + ph[PH_TOPK] + ph[PH_ORIENT];
    const double s3 = ph[PH_DESC];
    t.stage1_preproc_ms += s1;
    t.stage2_detect_ms += s2;
    t.stage3_describe_ms += s3;
    t.total_kernel_ms += s1 + s2 + s3;
    t.h2d_transfer_ms += ph[PH_H2D];
    t.d2h_transfer_ms += ph[PH_D2H];
    for (int k = 0; k < FK_COUNT; ++k) t.front_k_ms[k] += ph[k];
}

}  // namespace helper

#endif  // STITCH_HELPER_FRONT_WORKSPACE_CUH
