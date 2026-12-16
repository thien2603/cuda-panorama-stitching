/**
 * @file v0/pipeline.cpp
 * @brief V0 sequential CPU pipeline coordinator (Stages 1-6) and .feat binary I/O.
 */

#include "internal.h"
#include "vfront/midterm_cpu.h"

#include <cstring>
#include <fstream>
#include <vector>

// Stages 1-3: midterm V0 (src/vfront/midterm_cpu.h), the reference for the CUDA front-ends V1-V4.
void front_v0(const ImageRGB& img, const StitchConfig& cfg_in,
              FeatureSet& out, StageTimings& t) {
    out.width = img.width;
    out.height = img.height;
    out.kps.clear();
    out.descs.clear();
    const StitchConfig cfg = s123::midterm_config(cfg_in);

    auto t1_s = v0::Clock::now();
    std::vector<s123::PyramidLevel> pyr;
    s123::build_pyramid(img, cfg, pyr);
    auto t1_e = v0::Clock::now();
    t.stage1_preproc_ms += v0::elapsed_ms(t1_s, t1_e);

    auto t2_s = v0::Clock::now();
    s123::detect_keypoints(pyr, cfg, out.kps);
    auto t2_e = v0::Clock::now();
    t.stage2_detect_ms += v0::elapsed_ms(t2_s, t2_e);

    auto t3_s = v0::Clock::now();
    int8_t pattern[256][4];
    s123::get_brief_pattern_midterm(pattern);
    s123::compute_descriptors(pyr, out.kps, pattern, out.descs);
    auto t3_e = v0::Clock::now();
    t.stage3_describe_ms += v0::elapsed_ms(t3_s, t3_e);
}

void back_v0(const ImageRGB& img_a, const ImageRGB& img_b,
             const FeatureSet& fa, const FeatureSet& fb,
             const StitchConfig& cfg, StitchResult& res) {
    res.kp_a = static_cast<int>(fa.kps.size());
    res.kp_b = static_cast<int>(fb.kps.size());

    auto t4_s = v0::Clock::now();
    std::vector<Match> matches;
    v0::match_descriptors(fa.descs, fb.descs, cfg, matches);
    auto t4_e = v0::Clock::now();
    res.timings.stage4_match_ms = v0::elapsed_ms(t4_s, t4_e);
    res.good_matches = static_cast<int>(matches.size());

    auto t5_s = v0::Clock::now();
    std::vector<float> ax(matches.size()), ay(matches.size());
    std::vector<float> bx(matches.size()), by(matches.size());
    for (size_t i = 0; i < matches.size(); ++i) {
        const Keypoint& ka = fa.kps[matches[i].idx_a];
        const Keypoint& kb = fb.kps[matches[i].idx_b];
        ax[i] = ka.x; ay[i] = ka.y;
        bx[i] = kb.x; by[i] = kb.y;
    }
    const float scaled_thresh = cfg.base_ransac_thresh * (static_cast<float>(img_a.width) / 1280.0f);
    double refine_ms = 0.0;
    const bool h_ok = v0::estimate_homography_ransac_impl(
        ax, ay, bx, by, cfg.ransac_iterations, scaled_thresh, cfg.ransac_seed,
        res.H, res.inliers, &refine_ms);
    auto t5_e = v0::Clock::now();
    res.timings.stage5_homography_ms = v0::elapsed_ms(t5_s, t5_e);
    res.timings.stage5_cpu_refine_ms = refine_ms;

    auto t6_s = v0::Clock::now();
    bool warp_ok = false;
    if (h_ok && res.inliers >= 6) {
        warp_ok = v0::warp_and_blend(img_a, img_b, res.H, cfg.enable_gain_comp, res.panorama);
    }
    if (!warp_ok) {
        res.panorama = img_a;
        res.success = false;
        res.message = h_ok ? "Degenerate homography or canvas out of bounds"
                           : "Insufficient inliers for homography";
    } else {
        res.success = true;
        res.message = "OK";
    }
    auto t6_e = v0::Clock::now();
    res.timings.stage6_warp_blend_ms = v0::elapsed_ms(t6_s, t6_e);
}

StitchResult run_v0(const ImageRGB& img_a, const ImageRGB& img_b, const StitchConfig& cfg) {
    StitchResult res;
    auto t_start = v0::Clock::now();

    FeatureSet fa, fb;
    front_v0(img_a, cfg, fa, res.timings);
    front_v0(img_b, cfg, fb, res.timings);
    back_v0(img_a, img_b, fa, fb, cfg, res);

    auto t_end = v0::Clock::now();
    res.timings.h2d_transfer_ms = 0.0;
    res.timings.d2h_transfer_ms = 0.0;
    res.timings.total_kernel_ms = 0.0;
    res.timings.total_compute_ms =
        res.timings.stage1_preproc_ms + res.timings.stage2_detect_ms +
        res.timings.stage3_describe_ms + res.timings.stage4_match_ms +
        res.timings.stage5_homography_ms + res.timings.stage6_warp_blend_ms;
    res.timings.end_to_end_ms = v0::elapsed_ms(t_start, t_end);
    return res;
}

bool save_feature_set(const std::string& path, const FeatureSet& fs) {
    std::ofstream ofs(path.c_str(), std::ios::binary);
    if (!ofs) return false;

    const char magic[4] = {'F', 'E', 'A', 'T'};
    const int32_t n = static_cast<int32_t>(fs.kps.size());
    const int32_t w = static_cast<int32_t>(fs.width);
    const int32_t h = static_cast<int32_t>(fs.height);
    if (static_cast<size_t>(n) != fs.descs.size()) return false;

    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(int32_t));
    ofs.write(reinterpret_cast<const char*>(&w), sizeof(int32_t));
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(int32_t));

    for (int32_t i = 0; i < n; ++i) {
        const Keypoint& kp = fs.kps[static_cast<size_t>(i)];
        const float vals[6] = {kp.x, kp.y, kp.lx, kp.ly, kp.score, kp.angle};
        const int32_t lvl = static_cast<int32_t>(kp.level);
        ofs.write(reinterpret_cast<const char*>(vals), sizeof(vals));
        ofs.write(reinterpret_cast<const char*>(&lvl), sizeof(int32_t));
    }
    for (int32_t i = 0; i < n; ++i) {
        ofs.write(reinterpret_cast<const char*>(fs.descs[static_cast<size_t>(i)].words),
                  8 * sizeof(uint32_t));
    }
    return ofs.good();
}

bool load_feature_set(const std::string& path, FeatureSet& fs) {
    std::ifstream ifs(path.c_str(), std::ios::binary);
    if (!ifs) return false;

    char magic[4] = {0, 0, 0, 0};
    int32_t n = 0, w = 0, h = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(&n), sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(&w), sizeof(int32_t));
    ifs.read(reinterpret_cast<char*>(&h), sizeof(int32_t));
    if (!ifs || std::memcmp(magic, "FEAT", 4) != 0 || n < 0 || w < 0 || h < 0) {
        return false;
    }

    fs.width = static_cast<int>(w);
    fs.height = static_cast<int>(h);
    fs.kps.resize(static_cast<size_t>(n));
    fs.descs.resize(static_cast<size_t>(n));

    for (int32_t i = 0; i < n; ++i) {
        float vals[6] = {0};
        int32_t lvl = 0;
        ifs.read(reinterpret_cast<char*>(vals), sizeof(vals));
        ifs.read(reinterpret_cast<char*>(&lvl), sizeof(int32_t));
        Keypoint& kp = fs.kps[static_cast<size_t>(i)];
        kp.x = vals[0];
        kp.y = vals[1];
        kp.lx = vals[2];
        kp.ly = vals[3];
        kp.score = vals[4];
        kp.angle = vals[5];
        kp.level = static_cast<int>(lvl);
    }
    for (int32_t i = 0; i < n; ++i) {
        ifs.read(reinterpret_cast<char*>(fs.descs[static_cast<size_t>(i)].words),
                 8 * sizeof(uint32_t));
    }
    return ifs.good();
}
