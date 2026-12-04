/**
 * @file cuda_utils.cuh
 * @brief CUDA error-checking macros, GPU device query, and CUDA event timer helpers.
 *        Guarded with __CUDACC__ so the shared codebase compiles cleanly both via
 *        nvcc on Google Colab / CUDA systems and via host g++ for V0 validation.
 *
 * Authors: Group 12 — Tran Danh Thien (23127120), Thieu Quang Vinh (23127143)
 */

#ifndef STITCH_CUDA_UTILS_CUH
#define STITCH_CUDA_UTILS_CUH

#include <cstdio>
#include <cstdlib>
#include <string>

#ifdef __CUDACC__
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err__));                 \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

struct CudaTimer {
    cudaEvent_t start_ev;
    cudaEvent_t stop_ev;
    CudaTimer() {
        CUDA_CHECK(cudaEventCreate(&start_ev));
        CUDA_CHECK(cudaEventCreate(&stop_ev));
    }
    ~CudaTimer() {
        cudaEventDestroy(start_ev);
        cudaEventDestroy(stop_ev);
    }
    void start(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(start_ev, stream));
    }
    float stop(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(stop_ev, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_ev));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_ev, stop_ev));
        return ms;
    }
};

inline std::string query_gpu_name() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return "No CUDA device detected";
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return "Unknown CUDA GPU";
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s (SM %d.%d, %.1f GB VRAM)",
                  prop.name, prop.major, prop.minor,
                  static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    return std::string(buf);
}

#else

inline std::string query_gpu_name() {
    return "CPU Host Build (compiled without nvcc; GPU runtime unavailable in this binary)";
}

#endif  // __CUDACC__

#endif  // STITCH_CUDA_UTILS_CUH

