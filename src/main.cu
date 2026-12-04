/**
 * @file main.cu
 * @brief Command-line runner and benchmarking harness for CSC14120 Panorama Stitching.
 *
 * Usage:
 *   ./stitch <left_image> <right_image> <output_image> --version <0|1|...> [--runs N]
 *            [--save-h <file.txt>] [--no-gain]
 *   ./stitch --unit-test-ransac
 *
 * Compiles with both nvcc (on CUDA systems / Google Colab) and host g++ (for V0 CPU
 * builds via `g++ -O3 -std=c++11 -x c++ src/main.cu src/v0_orb_stitch.cpp src/stb_impl.cpp`).
 *
 * Authors: Group 12 — Tran Danh Thien (23127120), Thieu Quang Vinh (23127143)
 */

#include "common.h"
#include "cuda_utils.cuh"
#include "versions.h"
#include "stb_image.h"
#include "stb_image_write.h"

#include <algorithm>
#include <cctype>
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

static bool load_image_rgb(const std::string& path, ImageRGB& img) {
    int w = 0, h = 0, ch = 0;
    unsigned char* raw = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!raw) {
        std::fprintf(stderr, "Error: cannot load image '%s' (%s)\n",
                     path.c_str(), stbi_failure_reason());
        return false;
    }
    img.width = w;
    img.height = h;
    img.data.assign(raw, raw + static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    stbi_image_free(raw);
    return true;
}

static bool save_image_rgb(const std::string& path, const ImageRGB& img) {
    if (img.empty()) return false;
    std::string ext;
    auto dot = path.find_last_of('.');
    if (dot != std::string::npos) {
        ext = path.substr(dot);
        for (size_t i = 0; i < ext.size(); ++i) {
            ext[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(ext[i])));
        }
    }
    int ok = 0;
    if (ext == ".png") {
        ok = stbi_write_png(path.c_str(), img.width, img.height, 3,
                            img.data.data(), img.width * 3);
    } else if (ext == ".bmp") {
        ok = stbi_write_bmp(path.c_str(), img.width, img.height, 3, img.data.data());
    } else {
        ok = stbi_write_jpg(path.c_str(), img.width, img.height, 3, img.data.data(), 95);
    }
    if (!ok) {
        std::fprintf(stderr, "Error: failed to write output image '%s'\n", path.c_str());
        return false;
    }
    return true;
}

static int run_unit_test_ransac() {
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
    bool ok = estimate_homography_ransac_cpu(
        ax, ay, bx, by, 2000, 3.0f, 42u, H_est, est_inliers);
    if (!ok) {
        std::fprintf(stderr, "RANSAC unit test FAILED to estimate H\n");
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
    std::printf("STAGE5_UNIT_TEST: inliers=%d/%d mean_corner_err=%.4f px max_corner_err=%.4f px\n",
                est_inliers, n_inliers, sum_err / 4.0, max_err);
    return (max_err < 2.0) ? 0 : 1;
}

static void print_usage(const char* prog) {
    std::printf(
        "Usage:\n"
        "  %s <left_image> <right_image> <output_image> --version <0|1|...> [--runs N] [--save-h path] [--no-gain]\n"
        "  %s --unit-test-ransac\n",
        prog, prog);
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--unit-test-ransac") {
        return run_unit_test_ransac();
    }

    std::vector<std::string> pos;
    int version = 0;
    int runs = 5;
    std::string save_h_path;
    StitchConfig cfg;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--version" && i + 1 < argc) {
            version = std::atoi(argv[++i]);
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--save-h" && i + 1 < argc) {
            save_h_path = argv[++i];
        } else if (arg == "--no-gain") {
            cfg.enable_gain_comp = false;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            pos.push_back(arg);
        }
    }

    if (pos.size() < 3) {
        print_usage(argv[0]);
        return 1;
    }

    const std::string left_path = pos[0];
    const std::string right_path = pos[1];
    const std::string out_path = pos[2];

    if (version != 0) {
        std::fprintf(stderr,
                     "Error: version %d is not implemented yet (Midterm deliverable covers V0 only).\n",
                     version);
        return 2;
    }

    ImageRGB img_a, img_b;
    if (!load_image_rgb(left_path, img_a) || !load_image_rgb(right_path, img_b)) {
        return 1;
    }

    std::string gpu_name = query_gpu_name();

    // Warm-up run (excluded from timed runs per Section 4.2)
    StitchResult warmup = run_v0(img_a, img_b, cfg);

    StageTimings avg_t;
    StageTimings min_t;
    min_t.stage1_preproc_ms = 1e30;
    min_t.stage2_detect_ms = 1e30;
    min_t.stage3_describe_ms = 1e30;
    min_t.stage4_match_ms = 1e30;
    min_t.stage5_homography_ms = 1e30;
    min_t.stage6_warp_blend_ms = 1e30;
    min_t.total_compute_ms = 1e30;
    min_t.end_to_end_ms = 1e30;

    StitchResult last_res = warmup;
    for (int r = 0; r < runs; ++r) {
        StitchResult cur = run_v0(img_a, img_b, cfg);
        const StageTimings& t = cur.timings;
        avg_t.stage1_preproc_ms += t.stage1_preproc_ms;
        avg_t.stage2_detect_ms += t.stage2_detect_ms;
        avg_t.stage3_describe_ms += t.stage3_describe_ms;
        avg_t.stage4_match_ms += t.stage4_match_ms;
        avg_t.stage5_homography_ms += t.stage5_homography_ms;
        avg_t.stage6_warp_blend_ms += t.stage6_warp_blend_ms;
        avg_t.h2d_transfer_ms += t.h2d_transfer_ms;
        avg_t.d2h_transfer_ms += t.d2h_transfer_ms;
        avg_t.total_compute_ms += t.total_compute_ms;
        avg_t.end_to_end_ms += t.end_to_end_ms;

        min_t.stage1_preproc_ms = std::min(min_t.stage1_preproc_ms, t.stage1_preproc_ms);
        min_t.stage2_detect_ms = std::min(min_t.stage2_detect_ms, t.stage2_detect_ms);
        min_t.stage3_describe_ms = std::min(min_t.stage3_describe_ms, t.stage3_describe_ms);
        min_t.stage4_match_ms = std::min(min_t.stage4_match_ms, t.stage4_match_ms);
        min_t.stage5_homography_ms = std::min(min_t.stage5_homography_ms, t.stage5_homography_ms);
        min_t.stage6_warp_blend_ms = std::min(min_t.stage6_warp_blend_ms, t.stage6_warp_blend_ms);
        min_t.total_compute_ms = std::min(min_t.total_compute_ms, t.total_compute_ms);
        min_t.end_to_end_ms = std::min(min_t.end_to_end_ms, t.end_to_end_ms);
        last_res = std::move(cur);
    }

    const double inv_r = 1.0 / static_cast<double>(runs);
    avg_t.stage1_preproc_ms *= inv_r;
    avg_t.stage2_detect_ms *= inv_r;
    avg_t.stage3_describe_ms *= inv_r;
    avg_t.stage4_match_ms *= inv_r;
    avg_t.stage5_homography_ms *= inv_r;
    avg_t.stage6_warp_blend_ms *= inv_r;
    avg_t.h2d_transfer_ms *= inv_r;
    avg_t.d2h_transfer_ms *= inv_r;
    avg_t.total_compute_ms *= inv_r;
    avg_t.end_to_end_ms *= inv_r;

    if (!save_image_rgb(out_path, last_res.panorama)) {
        return 1;
    }

    auto pct = [&](double v) -> double {
        return (avg_t.end_to_end_ms > 0.0) ? (100.0 * v / avg_t.end_to_end_ms) : 0.0;
    };

    std::printf("==================================================================\n");
    std::printf("CSC14120 Panorama Stitcher — Version V%d | Runs: %d (after 1 warmup)\n", version, runs);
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
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "6. Warping & Blending", avg_t.stage6_warp_blend_ms, min_t.stage6_warp_blend_ms, pct(avg_t.stage6_warp_blend_ms));
    std::printf("------------------------------------------------------------------\n");
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "Total Compute", avg_t.total_compute_ms, min_t.total_compute_ms, pct(avg_t.total_compute_ms));
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "H2D + D2H Transfer", avg_t.h2d_transfer_ms + avg_t.d2h_transfer_ms, 0.0, 0.0);
    std::printf("%-30s %10.3f %10.3f %7.2f%%\n", "End-to-End (excl. disk I/O)", avg_t.end_to_end_ms, min_t.end_to_end_ms, 100.0);
    std::printf("==================================================================\n");

    std::ostringstream js;
    js << std::fixed << std::setprecision(8)
       << "{"
       << "\"version\":" << version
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
       << ",\"stage6_ms\":" << avg_t.stage6_warp_blend_ms
       << ",\"compute_ms\":" << avg_t.total_compute_ms
       << ",\"transfer_ms\":" << (avg_t.h2d_transfer_ms + avg_t.d2h_transfer_ms)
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

