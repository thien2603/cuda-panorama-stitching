/**
 * @file main.cu
 * @brief Command-line runner, front/back dispatcher, and benchmarking harness
 *        for CSC14120 Panorama Stitching (V0 CPU + CUDA V1..V4).
 *
 * Usage:
 *   ./stitch <left_image> <right_image> <output_image> --version <0|1|...>
 *            [--front <0|1|...>] [--runs N] [--save-h <file.json>]
 *            [--dump-features <prefix>] [--no-gain]
 *   ./stitch --unit-test-ransac
 *
 * Compiles with both nvcc (on CUDA systems / Google Colab) and host g++ (for V0 CPU
 * builds via `g++ -O3 -std=c++11 -Isrc -x c++ src/main.cu -x none src/v0_*.cpp -o build/stitch`).
 * Image I/O uses pure C++ binary PPM (P6) with zero external image libraries.
 */

#include "common.h"
#include "cuda_utils.cuh"
#include "versions.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using HostClock = std::chrono::high_resolution_clock;

inline double host_elapsed_ms(HostClock::time_point t0, HostClock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

// Pure C++ binary PPM (P6) reader/writer — zero external image libraries.
bool read_ppm_token(FILE* f, std::string& tok) {
    tok.clear();
    int ch = std::fgetc(f);
    while (ch != EOF) {
        if (std::isspace(ch)) {
            ch = std::fgetc(f);
        } else if (ch == '#') {
            while (ch != EOF && ch != '\n') ch = std::fgetc(f);
        } else {
            break;
        }
    }
    if (ch == EOF) return false;
    while (ch != EOF && !std::isspace(ch) && ch != '#') {
        tok.push_back(static_cast<char>(ch));
        ch = std::fgetc(f);
    }
    if (ch == '#') {
        while (ch != EOF && ch != '\n') ch = std::fgetc(f);
    }
    return !tok.empty();
}

bool load_image_rgb(const std::string& path, ImageRGB& img) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "Error: cannot open PPM image '%s'\n", path.c_str());
        return false;
    }
    std::string magic, w_s, h_s, mv_s;
    if (!read_ppm_token(f, magic) || magic != "P6" ||
        !read_ppm_token(f, w_s) || !read_ppm_token(f, h_s) || !read_ppm_token(f, mv_s)) {
        std::fprintf(stderr, "Error: invalid binary PPM (P6) header in '%s'\n", path.c_str());
        std::fclose(f);
        return false;
    }
    const int w = std::atoi(w_s.c_str());
    const int h = std::atoi(h_s.c_str());
    const int maxval = std::atoi(mv_s.c_str());
    if (w <= 0 || h <= 0 || maxval != 255) {
        std::fprintf(stderr, "Error: unsupported PPM dimensions/maxval (%dx%d, max=%d) in '%s'\n",
                     w, h, maxval, path.c_str());
        std::fclose(f);
        return false;
    }
    const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    img.width = w;
    img.height = h;
    img.data.resize(nbytes);
    const size_t got = std::fread(img.data.data(), 1, nbytes, f);
    std::fclose(f);
    if (got != nbytes) {
        std::fprintf(stderr, "Error: truncated PPM pixel data in '%s' (got %zu/%zu bytes)\n",
                     path.c_str(), got, nbytes);
        img.data.clear();
        img.width = img.height = 0;
        return false;
    }
    return true;
}

bool save_image_rgb(const std::string& path, const ImageRGB& img) {
    if (img.empty()) return false;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "Error: cannot open output PPM '%s'\n", path.c_str());
        return false;
    }
    std::fprintf(f, "P6\n%d %d\n255\n", img.width, img.height);
    const size_t nbytes = img.data.size();
    const size_t wrote = std::fwrite(img.data.data(), 1, nbytes, f);
    std::fclose(f);
    if (wrote != nbytes) {
        std::fprintf(stderr, "Error: failed to write output PPM '%s'\n", path.c_str());
        return false;
    }
    return true;
}

int run_unit_test_ransac(int ver) {
    // Independent Stage-5 verification using synthetic 2D correspondences with
    // Gaussian noise (sigma = 0.5 px) and 30% gross outliers.
    const double H_gt[9] = {
        0.94, -0.07, 420.0,
        0.06,  0.96, -32.0,
        1.1e-4, -4.5e-5, 1.0
    };
    const int n_inliers = 140;
    const int n_outliers = 60;
    const int n_total = n_inliers + n_outliers;

    std::mt19937 rng(12345u);
    std::uniform_real_distribution<float> ux(0.0f, 1279.0f);
    std::uniform_real_distribution<float> uy(0.0f, 719.0f);
    std::normal_distribution<float> noise(0.0f, 0.5f);

    std::vector<float> ax(n_total), ay(n_total), bx(n_total), by(n_total);
    for (int i = 0; i < n_inliers; ++i) {
        float x = ux(rng);
        float y = uy(rng);
        double px, py, pw;
        project_point(H_gt, x, y, px, py, pw);
        bx[i] = x;
        by[i] = y;
        ax[i] = static_cast<float>(px) + noise(rng);
        ay[i] = static_cast<float>(py) + noise(rng);
    }
    for (int i = n_inliers; i < n_total; ++i) {
        bx[i] = ux(rng);
        by[i] = uy(rng);
        ax[i] = ux(rng);
        ay[i] = uy(rng);
    }

    double H_est[9];
    int est_inliers = 0;
    bool ok = false;
    double k_ms = 0.0, h2d_ms = 0.0, d2h_ms = 0.0, ref_ms = 0.0;
    if (ver == 0) {
        ok = estimate_homography_ransac_cpu(
            ax, ay, bx, by, 2000, 3.0f, 42u, H_est, est_inliers);
    } else {
        RansacGpuFn fn = get_ransac_gpu(ver);
        if (!fn) {
            std::fprintf(stderr, "Error: GPU RANSAC V%d is not compiled/linked in this binary.\n", ver);
            return 2;
        }
        ok = fn(ax, ay, bx, by, 2000, 3.0f, 42u, H_est, est_inliers,
                &k_ms, &h2d_ms, &d2h_ms, &ref_ms);
    }
    if (!ok) {
        std::fprintf(stderr, "RANSAC V%d unit test FAILED to estimate H\n", ver);
        return 1;
    }

    const double corners[4][2] = {{0, 0}, {1279, 0}, {1279, 719}, {0, 719}};
    double max_err = 0.0, sum_err = 0.0;
    for (int c = 0; c < 4; ++c) {
        double gx, gy, gw, ex, ey, ew;
        project_point(H_gt, corners[c][0], corners[c][1], gx, gy, gw);
        project_point(H_est, corners[c][0], corners[c][1], ex, ey, ew);
        double d = std::sqrt((gx - ex) * (gx - ex) + (gy - ey) * (gy - ey));
        sum_err += d;
        max_err = std::max(max_err, d);
    }
    if (ver == 0) {
        std::printf("STAGE5_UNIT_TEST: inliers=%d/%d mean_corner_err=%.4f px max_corner_err=%.4f px\n",
                    est_inliers, n_inliers, sum_err / 4.0, max_err);
    } else {
        std::printf("STAGE5_UNIT_TEST_V%d: inliers=%d/%d mean_corner_err=%.4f px max_corner_err=%.4f px | kernel=%.3fms h2d=%.3fms d2h=%.3fms refine=%.3fms\n",
                    ver, est_inliers, n_inliers, sum_err / 4.0, max_err, k_ms, h2d_ms, d2h_ms, ref_ms);
    }
    return (max_err < 2.0) ? 0 : 1;
}

StitchResult run_pipeline(
    int front_ver, int back_ver,
    const ImageRGB& img_a, const ImageRGB& img_b,
    const StitchConfig& cfg,
    FeatureSet* dump_fa = nullptr,
    FeatureSet* dump_fb = nullptr) {
    StitchResult res;
    auto t_start = HostClock::now();

    if (front_ver == 0 && back_ver == 0) {
        FeatureSet fa, fb;
        front_v0(img_a, cfg, fa, res.timings);
        front_v0(img_b, cfg, fb, res.timings);
        back_v0(img_a, img_b, fa, fb, cfg, res);
        if (dump_fa) *dump_fa = std::move(fa);
        if (dump_fb) *dump_fb = std::move(fb);
    } else if (front_ver == 0 && back_ver >= 1) {
        BackGpuFn back_fn = get_back_gpu(back_ver);
        FeatureSet fa, fb;
        front_v0(img_a, cfg, fa, res.timings);
        front_v0(img_b, cfg, fb, res.timings);

        DeviceFeatures d_fa, d_fb;
        double h2d_a = 0.0, h2d_b = 0.0;
        upload_features(fa, d_fa, &h2d_a);
        upload_features(fb, d_fb, &h2d_b);
        res.timings.h2d_transfer_ms += (h2d_a + h2d_b);

        back_fn(img_a, img_b, d_fa, d_fb, cfg, res);
        free_device_features(d_fa);
        free_device_features(d_fb);

        if (dump_fa) *dump_fa = std::move(fa);
        if (dump_fb) *dump_fb = std::move(fb);
    } else if (front_ver >= 1 && back_ver == 0) {
        FrontGpuFn front_fn = get_front_gpu(front_ver);
        DeviceFeatures d_fa, d_fb;
        front_fn(img_a, cfg, d_fa, nullptr, res.timings);
        front_fn(img_b, cfg, d_fb, nullptr, res.timings);

        FeatureSet fa, fb;
        double d2h_a = 0.0, d2h_b = 0.0;
        download_features(d_fa, fa, &d2h_a);
        download_features(d_fb, fb, &d2h_b);
        res.timings.d2h_transfer_ms += (d2h_a + d2h_b);
        free_device_features(d_fa);
        free_device_features(d_fb);

        back_v0(img_a, img_b, fa, fb, cfg, res);
        if (dump_fa) *dump_fa = std::move(fa);
        if (dump_fb) *dump_fb = std::move(fb);
    } else {
        FrontGpuFn front_fn = get_front_gpu(front_ver);
        BackGpuFn back_fn = get_back_gpu(back_ver);
        DeviceFeatures d_fa, d_fb;
#ifdef __CUDACC__
        if (front_ver >= 4) {
            cudaStream_t sA = nullptr, sB = nullptr;
            CUDA_CHECK(cudaStreamCreate(&sA));
            CUDA_CHECK(cudaStreamCreate(&sB));
            front_fn(img_a, cfg, d_fa, sA, res.timings);
            front_fn(img_b, cfg, d_fb, sB, res.timings);
            CUDA_CHECK(cudaStreamSynchronize(sA));
            CUDA_CHECK(cudaStreamSynchronize(sB));
            CUDA_CHECK(cudaStreamDestroy(sA));
            CUDA_CHECK(cudaStreamDestroy(sB));
        } else {
            front_fn(img_a, cfg, d_fa, nullptr, res.timings);
            front_fn(img_b, cfg, d_fb, nullptr, res.timings);
        }
#else
        front_fn(img_a, cfg, d_fa, nullptr, res.timings);
        front_fn(img_b, cfg, d_fb, nullptr, res.timings);
#endif
        back_fn(img_a, img_b, d_fa, d_fb, cfg, res);

        if (dump_fa) download_features(d_fa, *dump_fa, nullptr);
        if (dump_fb) download_features(d_fb, *dump_fb, nullptr);
        free_device_features(d_fa);
        free_device_features(d_fb);
    }

    auto t_end = HostClock::now();
    res.timings.total_compute_ms =
        res.timings.stage1_preproc_ms + res.timings.stage2_detect_ms +
        res.timings.stage3_describe_ms + res.timings.stage4_match_ms +
        res.timings.stage5_homography_ms + res.timings.stage6_warp_blend_ms;
    res.timings.end_to_end_ms = host_elapsed_ms(t_start, t_end);
    return res;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage:\n"
        "  %s <left_image> <right_image> <output_image> --version <0|1|...> "
        "[--front <0|1|...>] [--runs N] [--save-h path] [--dump-features prefix] [--no-gain]\n"
        "  %s --unit-test-ransac [--version <0|1|...>]\n",
        prog, prog);
}

}  // namespace

int main(int argc, char** argv) {
    bool unit_test_ransac = false;
    std::vector<std::string> pos;
    int version = 0;
    int front_ver = -1;  // defaults to `version`
    int runs = 5;
    std::string save_h_path;
    std::string dump_feat_prefix;
    StitchConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--unit-test-ransac") {
            unit_test_ransac = true;
        } else if (arg == "--version" && i + 1 < argc) {
            version = std::atoi(argv[++i]);
        } else if (arg == "--front" && i + 1 < argc) {
            front_ver = std::atoi(argv[++i]);
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--save-h" && i + 1 < argc) {
            save_h_path = argv[++i];
        } else if (arg == "--dump-features" && i + 1 < argc) {
            dump_feat_prefix = argv[++i];
        } else if (arg == "--no-gain") {
            cfg.enable_gain_comp = false;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            pos.push_back(arg);
        }
    }

    if (unit_test_ransac) {
        return run_unit_test_ransac(version);
    }

    if (pos.size() < 3) {
        print_usage(argv[0]);
        return 1;
    }

    if (front_ver < 0) front_ver = version;
    const int back_ver = version;

    const std::string left_path = pos[0];
    const std::string right_path = pos[1];
    const std::string out_path = pos[2];

    // Validate requested front/back implementations are compiled & linked
    if (front_ver < 0 || (front_ver > 0 && get_front_gpu(front_ver) == nullptr)) {
        std::fprintf(stderr,
                     "Error: front-end version V%d is not compiled/linked in this binary.\n",
                     front_ver);
        return 2;
    }
    if (back_ver < 0 || (back_ver > 0 && get_back_gpu(back_ver) == nullptr)) {
        std::fprintf(stderr,
                     "Error: back-end version V%d is not compiled/linked in this binary.\n",
                     back_ver);
        return 2;
    }

    ImageRGB img_a, img_b;
    if (!load_image_rgb(left_path, img_a) || !load_image_rgb(right_path, img_b)) {
        return 1;
    }

    std::string gpu_name = query_gpu_name();

    // Warm-up run (excluded from timed runs per SUBMISSION_FULL.md Section 4.2)
    // If --dump-features is requested, capture features during warm-up so timed runs stay pure.
    FeatureSet dumped_fa, dumped_fb;
    const bool want_dump = !dump_feat_prefix.empty();
    StitchResult warmup = run_pipeline(
        front_ver, back_ver, img_a, img_b, cfg,
        want_dump ? &dumped_fa : nullptr,
        want_dump ? &dumped_fb : nullptr);

    if (want_dump) {
        std::string fa_path = dump_feat_prefix + "_A.feat";
        std::string fb_path = dump_feat_prefix + "_B.feat";
        if (!save_feature_set(fa_path, dumped_fa) || !save_feature_set(fb_path, dumped_fb)) {
            std::fprintf(stderr, "Error: failed to write dumped features to '%s_{A,B}.feat'\n",
                         dump_feat_prefix.c_str());
            return 1;
        }
    }

    StageTimings avg_t;
    StageTimings min_t;
    min_t.stage1_preproc_ms = 1e30;
    min_t.stage2_detect_ms = 1e30;
    min_t.stage3_describe_ms = 1e30;
    min_t.stage4_match_ms = 1e30;
    min_t.stage5_homography_ms = 1e30;
    min_t.stage5_cpu_refine_ms = 1e30;
    min_t.stage6_warp_blend_ms = 1e30;
    min_t.h2d_transfer_ms = 1e30;
    min_t.d2h_transfer_ms = 1e30;
    min_t.total_kernel_ms = 1e30;
    min_t.total_compute_ms = 1e30;
    min_t.end_to_end_ms = 1e30;
    double min_transfer_total_ms = 1e30;

    StitchResult last_res = std::move(warmup);
    for (int r = 0; r < runs; ++r) {
        StitchResult cur = run_pipeline(front_ver, back_ver, img_a, img_b, cfg);
        const StageTimings& t = cur.timings;
        avg_t.stage1_preproc_ms += t.stage1_preproc_ms;
        avg_t.stage2_detect_ms += t.stage2_detect_ms;
        avg_t.stage3_describe_ms += t.stage3_describe_ms;
        avg_t.stage4_match_ms += t.stage4_match_ms;
        avg_t.stage5_homography_ms += t.stage5_homography_ms;
        avg_t.stage5_cpu_refine_ms += t.stage5_cpu_refine_ms;
        avg_t.stage6_warp_blend_ms += t.stage6_warp_blend_ms;
        avg_t.h2d_transfer_ms += t.h2d_transfer_ms;
        avg_t.d2h_transfer_ms += t.d2h_transfer_ms;
        avg_t.total_kernel_ms += t.total_kernel_ms;
        avg_t.total_compute_ms += t.total_compute_ms;
        avg_t.end_to_end_ms += t.end_to_end_ms;

        min_t.stage1_preproc_ms = std::min(min_t.stage1_preproc_ms, t.stage1_preproc_ms);
        min_t.stage2_detect_ms = std::min(min_t.stage2_detect_ms, t.stage2_detect_ms);
        min_t.stage3_describe_ms = std::min(min_t.stage3_describe_ms, t.stage3_describe_ms);
        min_t.stage4_match_ms = std::min(min_t.stage4_match_ms, t.stage4_match_ms);
        min_t.stage5_homography_ms = std::min(min_t.stage5_homography_ms, t.stage5_homography_ms);
        min_t.stage5_cpu_refine_ms = std::min(min_t.stage5_cpu_refine_ms, t.stage5_cpu_refine_ms);
        min_t.stage6_warp_blend_ms = std::min(min_t.stage6_warp_blend_ms, t.stage6_warp_blend_ms);
        min_t.h2d_transfer_ms = std::min(min_t.h2d_transfer_ms, t.h2d_transfer_ms);
        min_t.d2h_transfer_ms = std::min(min_t.d2h_transfer_ms, t.d2h_transfer_ms);
        min_t.total_kernel_ms = std::min(min_t.total_kernel_ms, t.total_kernel_ms);
        min_t.total_compute_ms = std::min(min_t.total_compute_ms, t.total_compute_ms);
        min_t.end_to_end_ms = std::min(min_t.end_to_end_ms, t.end_to_end_ms);
        min_transfer_total_ms = std::min(min_transfer_total_ms, t.h2d_transfer_ms + t.d2h_transfer_ms);

        last_res = std::move(cur);
    }

    const double inv_r = 1.0 / static_cast<double>(runs);
    avg_t.stage1_preproc_ms *= inv_r;
    avg_t.stage2_detect_ms *= inv_r;
    avg_t.stage3_describe_ms *= inv_r;
    avg_t.stage4_match_ms *= inv_r;
    avg_t.stage5_homography_ms *= inv_r;
    avg_t.stage5_cpu_refine_ms *= inv_r;
    avg_t.stage6_warp_blend_ms *= inv_r;
    avg_t.h2d_transfer_ms *= inv_r;
    avg_t.d2h_transfer_ms *= inv_r;
    avg_t.total_kernel_ms *= inv_r;
    avg_t.total_compute_ms *= inv_r;
    avg_t.end_to_end_ms *= inv_r;

    if (!save_image_rgb(out_path, last_res.panorama)) {
        return 1;
    }

    auto pct = [&](double v) -> double {
        return (avg_t.end_to_end_ms > 0.0) ? (100.0 * v / avg_t.end_to_end_ms) : 0.0;
    };

    const double avg_transfer_total_ms = avg_t.h2d_transfer_ms + avg_t.d2h_transfer_ms;

    std::printf("==================================================================\n");
    std::printf("CSC14120 Panorama Stitcher — Front V%d / Back V%d | Runs: %d (after 1 warmup)\n",
                front_ver, back_ver, runs);
    std::printf("Device   : %s\n", gpu_name.c_str());
    std::printf("Input A  : %dx%d | Input B: %dx%d | Output: %dx%d\n",
                img_a.width, img_a.height, img_b.width, img_b.height,
                last_res.panorama.width, last_res.panorama.height);
    std::printf("Features : kpA=%d, kpB=%d, good_matches=%d, inliers=%d (%s)\n",
                last_res.kp_a, last_res.kp_b, last_res.good_matches, last_res.inliers,
                last_res.success ? "OK" : last_res.message.c_str());
    std::printf("------------------------------------------------------------------\n");
    std::printf("%-30s %10s %10s %8s\n", "Stage", "Avg (ms)", "Min (ms)", "Share");
    std::printf("------------------------------------------------------------------\n");
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "1. Preprocessing (Pyramid)", avg_t.stage1_preproc_ms, min_t.stage1_preproc_ms, pct(avg_t.stage1_preproc_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "2. Keypoint Detection", avg_t.stage2_detect_ms, min_t.stage2_detect_ms, pct(avg_t.stage2_detect_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "3. Descriptor Extraction", avg_t.stage3_describe_ms, min_t.stage3_describe_ms, pct(avg_t.stage3_describe_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "4. Feature Matching", avg_t.stage4_match_ms, min_t.stage4_match_ms, pct(avg_t.stage4_match_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "5. Homography (RANSAC+DLT)", avg_t.stage5_homography_ms, min_t.stage5_homography_ms, pct(avg_t.stage5_homography_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "   (incl. CPU DLT+LM refine)", avg_t.stage5_cpu_refine_ms, min_t.stage5_cpu_refine_ms, pct(avg_t.stage5_cpu_refine_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "6. Warping & Blending", avg_t.stage6_warp_blend_ms, min_t.stage6_warp_blend_ms, pct(avg_t.stage6_warp_blend_ms));
    std::printf("------------------------------------------------------------------\n");
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "Total Compute", avg_t.total_compute_ms, min_t.total_compute_ms, pct(avg_t.total_compute_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "Total Kernel Time", avg_t.total_kernel_ms, min_t.total_kernel_ms, pct(avg_t.total_kernel_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "H2D Transfer", avg_t.h2d_transfer_ms, min_t.h2d_transfer_ms, pct(avg_t.h2d_transfer_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "D2H Transfer", avg_t.d2h_transfer_ms, min_t.d2h_transfer_ms, pct(avg_t.d2h_transfer_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "H2D + D2H Transfer", avg_transfer_total_ms, min_transfer_total_ms, pct(avg_transfer_total_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "End-to-End (excl. disk I/O)", avg_t.end_to_end_ms, min_t.end_to_end_ms, 100.0);
    std::printf("==================================================================\n");

    std::ostringstream js;
    js << std::fixed << std::setprecision(8)
       << "{"
       << "\"version\":" << back_ver
       << ",\"front_version\":" << front_ver
       << ",\"back_version\":" << back_ver
       << ",\"gpu_name\":\"" << json_escape(gpu_name) << "\""
       << ",\"runs\":" << runs
       << ",\"width_a\":" << img_a.width
       << ",\"height_a\":" << img_a.height
       << ",\"width_b\":" << img_b.width
       << ",\"height_b\":" << img_b.height
       << ",\"out_width\":" << last_res.panorama.width
       << ",\"out_height\":" << last_res.panorama.height
       << ",\"kp_a\":" << last_res.kp_a
       << ",\"kp_b\":" << last_res.kp_b
       << ",\"good_matches\":" << last_res.good_matches
       << ",\"inliers\":" << last_res.inliers
       << ",\"success\":" << (last_res.success ? "true" : "false")
       << ",\"stage1_ms\":" << std::setprecision(4) << avg_t.stage1_preproc_ms
       << ",\"stage2_ms\":" << avg_t.stage2_detect_ms
       << ",\"stage3_ms\":" << avg_t.stage3_describe_ms
       << ",\"stage4_ms\":" << avg_t.stage4_match_ms
       << ",\"stage5_ms\":" << avg_t.stage5_homography_ms
       << ",\"stage5_cpu_refine_ms\":" << avg_t.stage5_cpu_refine_ms
       << ",\"stage6_ms\":" << avg_t.stage6_warp_blend_ms
       << ",\"kernel_ms\":" << avg_t.total_kernel_ms
       << ",\"compute_ms\":" << avg_t.total_compute_ms
       << ",\"h2d_ms\":" << avg_t.h2d_transfer_ms
       << ",\"d2h_ms\":" << avg_t.d2h_transfer_ms
       << ",\"transfer_ms\":" << avg_transfer_total_ms
       << ",\"transfer_min_ms\":" << min_transfer_total_ms
       << ",\"e2e_ms\":" << avg_t.end_to_end_ms
       << ",\"e2e_min_ms\":" << min_t.end_to_end_ms
       << ",\"H\":[" << std::setprecision(10);
    for (int i = 0; i < 9; ++i) {
        if (i > 0) js << ",";
        js << last_res.H[i];
    }
    js << "]}";
    std::printf("RESULT_JSON: %s\n", js.str().c_str());

    if (!save_h_path.empty()) {
        std::ofstream ofs(save_h_path.c_str());
        if (ofs) {
            ofs << js.str() << "\n";
        }
    }

    return 0;
}
