/**
 * @file v4/pipeline.cu
 * @brief V4 CUDA Pipeline & System-Level Optimization coordinator:
 *        - Reuses persistent GPU workspaces across warm-up and timed runs
 *        - Uses 2 front-end workspace slots for dual CUDA streams (sA, sB)
 *        - Reuses resident GPU RGB buffers from Stage 1 directly in Stage 6 (zero duplicate H2D)
 *        - Runs the exact same V2 (S4, S6) and V3 (S2, S5) kernels for 0.000 px V0 parity.
 */

#include "internal.cuh"
#include "helper/pipeline_common.cuh"
#include "helper/warp_blend.cuh"

#include <algorithm>
#include <map>
#include <vector>

namespace v4 {

PipelineCacheV4& get_pipeline_cache() {
    static thread_local std::map<int, PipelineCacheV4> cache_by_device;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    return cache_by_device[dev];
}

namespace {

FrontSlotV4& select_front_slot(PipelineCacheV4& cache, const ImageRGB& img) {
    const uint8_t* hptr = img.data.data();
    if (cache.front_slots[0].resident_host_ptr == hptr) return cache.front_slots[0];
    if (cache.front_slots[1].resident_host_ptr == hptr) return cache.front_slots[1];
    FrontSlotV4& slot = cache.front_slots[cache.next_slot & 1];
    cache.next_slot = (cache.next_slot + 1) & 1;
    return slot;
}

const uint8_t* find_resident_rgb(const PipelineCacheV4& cache, const ImageRGB& img) {
    const uint8_t* hptr = img.data.data();
    for (int s = 0; s < 2; ++s) {
        const FrontSlotV4& slot = cache.front_slots[s];
        if (slot.resident_host_ptr == hptr &&
            slot.resident_w == img.width &&
            slot.resident_h == img.height &&
            slot.d_rgb.ptr != nullptr) {
            return slot.d_rgb.ptr;
        }
    }
    return nullptr;
}

bool run_stage5_v4(
    const std::vector<float>& ax, const std::vector<float>& ay,
    const std::vector<float>& bx, const std::vector<float>& by,
    int iterations, float reproj_thresh, uint32_t seed,
    double out_H[9], int& out_inliers,
    double* out_kernel_ms, double* out_h2d_ms, double* out_d2h_ms,
    double* out_cpu_refine_ms) {
    const int n = static_cast<int>(ax.size());
    if (n < 4 || iterations <= 0) {
        out_inliers = 0;
        return false;
    }

    BackWorkspaceV4& bws = get_pipeline_cache().back;
    bws.d_ax.reserve(static_cast<size_t>(n));
    bws.d_ay.reserve(static_cast<size_t>(n));
    bws.d_bx.reserve(static_cast<size_t>(n));
    bws.d_by.reserve(static_cast<size_t>(n));
    bws.d_samples.reserve(static_cast<size_t>(iterations) * 4u);
    bws.d_counts.reserve(static_cast<size_t>(iterations));
    bws.d_err_sums.reserve(static_cast<size_t>(iterations));
    bws.d_Hs.reserve(static_cast<size_t>(iterations) * 9u);
    bws.d_best_count.reserve(1u);
    bws.d_best_H.reserve(9u);

    return v3::run_stage5_ransac_with_buffers(
        ax, ay, bx, by, iterations, reproj_thresh, seed,
        bws.d_ax.ptr, bws.d_ay.ptr, bws.d_bx.ptr, bws.d_by.ptr,
        bws.d_samples.ptr, bws.d_counts.ptr, bws.d_err_sums.ptr, bws.d_Hs.ptr,
        bws.d_best_count.ptr, bws.d_best_H.ptr, nullptr,
        out_H, out_inliers, out_kernel_ms, out_h2d_ms, out_d2h_ms, out_cpu_refine_ms);
}

}  // namespace
}  // namespace v4

void front_v4(const ImageRGB& img, const StitchConfig& cfg,
              DeviceFeatures& out, cudaStream_t stream, StageTimings& t) {
    free_device_features(out);
    out.width = img.width;
    out.height = img.height;
    if (img.empty()) return;

    v4::PipelineCacheV4& cache = v4::get_pipeline_cache();
    v4::FrontSlotV4& slot = v4::select_front_slot(cache, img);

    int L = 0;
    int w[helper::MAX_PYR_LEVELS] = {0};
    int h[helper::MAX_PYR_LEVELS] = {0};
    float scale[helper::MAX_PYR_LEVELS] = {1.0f};
    size_t offsets[helper::MAX_PYR_LEVELS] = {0};
    const size_t total_pyr_pixels = helper::compute_pyramid_geometry(
        img.width, img.height, cfg, L, w, h, scale, offsets);

    const size_t l0_pixels = static_cast<size_t>(w[0]) * static_cast<size_t>(h[0]);
    const size_t cap_kps = static_cast<size_t>(std::max(1, cfg.max_keypoints));

    // Reserve all reusable GPU buffers once (no cudaMalloc/cudaFree during steady-state runs)
    slot.d_rgb.reserve(img.data.size());
    slot.d_raw_flat.reserve(total_pyr_pixels);
    slot.d_smooth_flat.reserve(total_pyr_pixels);
    slot.d_blur_tmp.reserve(l0_pixels);
    slot.d_score_map.reserve(l0_pixels);
    slot.d_levels.reserve(static_cast<size_t>(L));
    slot.d_cell_sizes.reserve(static_cast<size_t>(L) * v3::NUM_CELLS);
    slot.d_level_offsets.reserve(static_cast<size_t>(L + 1));
    slot.d_selected.reserve(cap_kps);
    slot.d_lx.reserve(cap_kps);
    slot.d_ly.reserve(cap_kps);

    uint8_t* d_raw_ptrs[helper::MAX_PYR_LEVELS] = {nullptr};
    uint8_t* d_smooth_ptrs[helper::MAX_PYR_LEVELS] = {nullptr};
    for (int l = 0; l < L; ++l) {
        d_raw_ptrs[l] = slot.d_raw_flat.ptr + offsets[l];
        d_smooth_ptrs[l] = slot.d_smooth_flat.ptr + offsets[l];
    }

    std::vector<v3::LevelSpecV3> h_levels;
    size_t total_key_slots = 0;
    v3::build_level_specs(w, h, scale, d_raw_ptrs, d_smooth_ptrs, L, cfg,
                          h_levels, total_key_slots);
    slot.d_cell_keys.reserve(total_key_slots);

    // Upload analytical Gaussian weights & BRIEF pattern once per workspace slot
    if (!slot.constants_ready) {
        float h_gauss_k[2 * GAUSSIAN_RADIUS + 1];
        compute_gaussian_kernel_1d(GAUSSIAN_SIGMA, GAUSSIAN_RADIUS, h_gauss_k);
        slot.d_gauss_k.reserve(2 * GAUSSIAN_RADIUS + 1);
        CUDA_CHECK(cudaMemcpyAsync(slot.d_gauss_k.ptr, h_gauss_k, sizeof(h_gauss_k),
                                   cudaMemcpyHostToDevice, stream));

        int8_t h_pattern[256][4];
        get_brief_pattern(h_pattern);
        slot.d_pattern.reserve(256u * 4u);
        CUDA_CHECK(cudaMemcpyAsync(slot.d_pattern.ptr, &h_pattern[0][0],
                                   256u * 4u * sizeof(int8_t),
                                   cudaMemcpyHostToDevice, stream));
        slot.constants_ready = true;
    }

    // Allocate caller-owned DeviceFeatures (small: ~200 KB for 4000 kps)
    helper::alloc_device_features(out, cap_kps);

    // Single H2D RGB upload — retained in slot.d_rgb for zero-copy reuse in Stage 6!
    CudaTimer timer;
    timer.start(stream);
    CUDA_CHECK(cudaMemcpyAsync(slot.d_rgb.ptr, img.data.data(), img.data.size(),
                               cudaMemcpyHostToDevice, stream));
    t.h2d_transfer_ms += static_cast<double>(timer.stop(stream));
    slot.resident_host_ptr = img.data.data();
    slot.resident_w = img.width;
    slot.resident_h = img.height;

    // Stage 1: L1-friendly separable Gaussian pyramid on cached buffers
    double s1_ms = 0.0;
    v1::launch_stage1_on_device(slot.d_rgb.ptr, slot.d_blur_tmp.ptr, slot.d_gauss_k.ptr,
                                d_raw_ptrs, d_smooth_ptrs, w, h, L, stream, s1_ms);

    // Stage 2: V3 100% on-GPU Bitonic Sort + Parallel Rank-Merge Top-K + IC orientation
    double s2_ms = 0.0, s2_h2d_ms = 0.0, s2_d2h_ms = 0.0;
    v3::launch_stage2_on_device(
        cfg, h_levels, slot.d_levels.ptr, slot.d_score_map.ptr,
        slot.d_cell_keys.ptr, slot.d_cell_sizes.ptr, slot.d_level_offsets.ptr,
        slot.d_selected.ptr, out, slot.d_lx.ptr, slot.d_ly.ptr, stream,
        s2_ms, s2_h2d_ms, s2_d2h_ms);

    // Stage 3: rBRIEF descriptors using cached d_pattern
    const helper::PyramidMeta meta = helper::make_pyramid_meta(d_smooth_ptrs, w, h, L);
    double s3_ms = 0.0;
    v1::launch_stage3_on_device(meta, slot.d_lx.ptr, slot.d_ly.ptr,
                                slot.d_pattern.ptr, out, stream, s3_ms);

    t.stage1_preproc_ms += s1_ms;
    t.stage2_detect_ms += s2_ms;
    t.stage3_describe_ms += s3_ms;
    t.total_kernel_ms += (s1_ms + s2_ms + s3_ms);
    t.h2d_transfer_ms += s2_h2d_ms;
    t.d2h_transfer_ms += s2_d2h_ms;
}

void back_v4(const ImageRGB& img_a, const ImageRGB& img_b,
             const DeviceFeatures& fa, const DeviceFeatures& fb,
             const StitchConfig& cfg, StitchResult& res) {
    res.kp_a = fa.n;
    res.kp_b = fb.n;
    res.good_matches = 0;
    res.inliers = 0;
    res.success = false;

    v4::PipelineCacheV4& cache = v4::get_pipeline_cache();
    v4::BackWorkspaceV4& bws = cache.back;

    // Stage 4: V2 shared-memory tiled matching on cached GPU buffers
    std::vector<helper::GpuMatch> h_matches;
    double s4_kernel_ms = 0.0, s4_d2h_ms = 0.0;
    if (fa.n > 0 && fb.n >= 2) {
        bws.d_matches.reserve(static_cast<size_t>(fa.n));
        bws.d_match_count.reserve(1u);
        v2::launch_stage4_on_device(fa, fb, cfg, bws.d_matches.ptr, bws.d_match_count.ptr,
                                    nullptr, h_matches, s4_kernel_ms, s4_d2h_ms);
    }
    res.good_matches = static_cast<int>(h_matches.size());
    res.timings.stage4_match_ms = s4_kernel_ms;
    res.timings.total_kernel_ms += s4_kernel_ms;
    res.timings.d2h_transfer_ms += s4_d2h_ms;

    // Stage 5: V3 tree-reduction RANSAC on cached GPU buffers
    const bool h_ok = helper::run_stage5_and_record(
        img_a.width, h_matches, cfg, res, v4::run_stage5_v4);

    // Stage 6: Canvas bounds + V2 texture warp/blend reusing resident GPU RGB buffers
    double H_inv[9];
    helper::CanvasBounds cb;
    if (!helper::compute_panorama_canvas(img_a, img_b, h_ok, res, H_inv, cb)) {
        helper::fail_stage6_canvas(img_a, h_ok, res);
        return;
    }

    // Reuse resident RGB from Front V4 if present; fallback to cached H2D upload in hybrid mode
    const uint8_t* d_img_a = v4::find_resident_rgb(cache, img_a);
    const uint8_t* d_img_b = v4::find_resident_rgb(cache, img_b);

    CudaTimer timer;
    if (!d_img_a) {
        bws.d_fallback_a.reserve(img_a.data.size());
        timer.start();
        CUDA_CHECK(cudaMemcpyAsync(bws.d_fallback_a.ptr, img_a.data.data(), img_a.data.size(),
                                   cudaMemcpyHostToDevice));
        res.timings.h2d_transfer_ms += static_cast<double>(timer.stop());
        d_img_a = bws.d_fallback_a.ptr;
    }
    if (!d_img_b) {
        bws.d_fallback_b.reserve(img_b.data.size());
        timer.start();
        CUDA_CHECK(cudaMemcpyAsync(bws.d_fallback_b.ptr, img_b.data.data(), img_b.data.size(),
                                   cudaMemcpyHostToDevice));
        res.timings.h2d_transfer_ms += static_cast<double>(timer.stop());
        d_img_b = bws.d_fallback_b.ptr;
    }

    const size_t bytes_out = static_cast<size_t>(cb.out_w) * static_cast<size_t>(cb.out_h) * 3u;
    bws.d_accum.reserve(7u);
    bws.d_out_pano.reserve(bytes_out);

    double s6_kernel_ms = 0.0, s6_d2h_ms = 0.0;
    v2::launch_stage6_on_device(
        d_img_a, img_a.width, img_a.height,
        d_img_b, img_b.width, img_b.height,
        H_inv, cb.off_x, cb.off_y, cb.out_w, cb.out_h, cfg.enable_gain_comp,
        bws.d_accum.ptr, bws.d_out_pano.ptr, nullptr, s6_kernel_ms, s6_d2h_ms);

    res.panorama.width = cb.out_w;
    res.panorama.height = cb.out_h;
    res.panorama.data.resize(bytes_out);
    timer.start();
    CUDA_CHECK(cudaMemcpy(res.panorama.data.data(), bws.d_out_pano.ptr, bytes_out,
                          cudaMemcpyDeviceToHost));
    res.timings.d2h_transfer_ms += (s6_d2h_ms + static_cast<double>(timer.stop()));

    res.timings.stage6_warp_blend_ms = s6_kernel_ms;
    res.timings.total_kernel_ms += s6_kernel_ms;
    res.success = true;
    res.message = "OK";
}

REGISTER_FRONT_VERSION(4, front_v4)
REGISTER_BACK_VERSION(4, back_v4)
REGISTER_RANSAC_VERSION(4, v4::run_stage5_v4)
