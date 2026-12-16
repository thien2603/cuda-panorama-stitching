/**
 * @file helper/math_device.cuh
 * @brief Lightweight scalar math, clamping, grid-division, and alignment helpers
 *        shared across CUDA pipeline versions V1-V4.
 */

#ifndef STITCH_HELPER_MATH_DEVICE_CUH
#define STITCH_HELPER_MATH_DEVICE_CUH

#include <cstddef>

namespace helper {

__host__ __device__ __forceinline__ int div_up(int n, int d) {
    return (n + d - 1) / d;
}

__host__ __device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__host__ __device__ __forceinline__ float clamp_f(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline int next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

}  // namespace helper

#endif  // STITCH_HELPER_MATH_DEVICE_CUH
