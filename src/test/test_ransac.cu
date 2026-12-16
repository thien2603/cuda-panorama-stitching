/**
 * @file test/test_ransac.cu
 * @brief Independent Stage-5 RANSAC unit test using synthetic 2D correspondences
 *        with Gaussian noise (sigma = 0.5 px) and 30% gross outliers.
 */

#include "test_ransac.h"
#include "common.h"
#include "versions.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

/**
 * @file test/test_ransac.cu
 * @brief Independent Stage-5 RANSAC unit test using synthetic 2D correspondences
 *        with Gaussian noise (sigma = 0.5 px) and 30% gross outliers.
 */

#include "test_ransac.h"
#include "common.h"
#include "versions.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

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
