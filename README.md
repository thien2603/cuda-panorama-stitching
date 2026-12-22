# CUDA Panorama Stitching

A six-stage ORB panorama pipeline written from scratch in C++17 and CUDA, with no OpenCV or other external libraries. It has one sequential CPU baseline (V0) and four cumulative GPU versions (V1-V4). Each version starts from a bottleneck measured in the previous one.

**On a Tesla T4, V4 stitches a 4K pair in 47.6 ms, against 2,020 ms for the single-threaded CPU baseline (42x), with the same homography.**

## Results

End-to-end time per image pair in ms, excluding disk I/O. Tesla T4, mean of 4 scenes, 5 timed runs after 1 warm-up.

| Version | Main idea | 720p | 1080p | 4K | 4K speedup vs V0 |
|---|---|---:|---:|---:|---:|
| V0 | Sequential C++ | 628.2 | 657.5 | 2020.3 | 1.0x |
| V1 | Basic CUDA, global memory only | 25.4 | 40.1 | 86.5 | 23.4x |
| V2 | Bitonic Top-K, shared and constant memory | 9.6 | 16.5 | 63.4 | 31.9x |
| V3 | Warp compaction for Harris, tree reduction for RANSAC | 9.6 | 15.9 | 64.0 | 31.6x |
| V4 | Fused Stage 1 kernel, persistent device buffers | 7.1 | 12.1 | 47.6 | 42.4x |

What the profiler showed:

- **Top-K was starving the GPU.** V1 used one thread per grid cell, which kept only 3.1% of warp slots active. One block per cell with a bitonic sort cut Top-K from 16.98 ms to 0.21 ms at 4K (82x).
- **Intermediates larger than L2 were going through DRAM.** Fusing grayscale/downsampling and both Gaussian passes into one kernel, with the intermediate in shared memory, cut Stage 1 from 3.88 ms to 2.14 ms at 4K (1.8x).
- **Removing divergence did not pay off.** V3 split FAST and Harris and compacted candidates with `__ballot_sync`. The divergent code was too rare to matter, and clearing the larger score map cost more than was saved. V3 is about as fast as V2.
- **Transfers now dominate.** In V4 at 4K, kernels take 10.0 ms while host-to-device and device-to-host copies take 19.0 ms.

Correctness: on all 12 test pairs, V1-V4 keypoints and 256-bit descriptors match V0, and the homography corner error is 0.0000 px. Full measurements and Nsight Compute output are in [`Group12_Final_Report_T4.ipynb`](Group12_Final_Report_T4.ipynb) (in Vietnamese).

## Pipeline

| Stage | Algorithm | Code |
|---|---|---|
| 1. Preprocessing | Grayscale, 6-level pyramid (1.2x), separable Gaussian | `stage1_preproc` |
| 2. Detection | FAST-9, Harris 5x5, 3x3 NMS, Top-K on an 8x5 grid, orientation | `stage2_detect` |
| 3. Description | 256-bit rotated BRIEF | `stage3_describe` |
| 4. Matching | Hamming distance, ratio test | `stage4_match` |
| 5. Homography | RANSAC (2,000 hypotheses), normalized DLT, LM refinement | `stage5_homography` |
| 6. Warping | Inverse warp, gain compensation, blending | `stage6_warp_blend` |

`src/v0` holds the CPU baseline and `src/v1` to `src/v4` the CUDA versions. A stage missing from a version's folder is reused from an earlier version.

## Authors

This was a two-person project for CSC14120 Parallel Programming at VNUHCM - University of Science.

| Author | Work |
|---|---|
| Tran Danh Thien ([@thien2603](https://github.com/thien2603)) | Stages 1-3 (V0-V4): preprocessing, detection, description; their benchmarks and profiling |
| Thieu Quang Vinh ([@zinhcandoit](https://github.com/zinhcandoit)) | Stages 4-6 (V0-V4): matching, RANSAC homography, warping and blending; CLI, PPM I/O, RANSAC tests; device buffer reuse in V4 |

The original repository is [zinhcandoit/panorama_stitching](https://github.com/zinhcandoit/panorama_stitching). This copy keeps its full commit history.

## Build

Requires the CUDA Toolkit 12.x, a C++17 host compiler, and a GPU with compute capability 6.0 or later. Use about 4 GB of VRAM for 4K input.

```bash
# sm_75 = Tesla T4, sm_86 = RTX 30 series
nvcc -O3 -std=c++17 -arch=sm_75 -Isrc \
  src/main.cu src/v0/*.cpp src/v1/*.cu src/v2/*.cu src/v3/*.cu src/v4/*.cu src/test/*.cu \
  -o stitch
```

Also built and run on Windows with CUDA 12.3 and MSVC 19.38 on an RTX 3050 Laptop GPU. On that machine, V1-V4 found the same inlier count as V0 on all 9 standard pairs.

## Run

Input images are binary PPM (P6). Unpack the sample pairs and convert them:

```bash
unzip Group12_Dataset.zip
python3 -c 'import glob,os; from PIL import Image
for p in glob.glob("dataset/prepared/**/*.jpg", recursive=True):
    Image.open(p).convert("RGB").save(os.path.splitext(p)[0]+".ppm")'
```

```bash
D=dataset/prepared/site1_outdoor/large
./stitch $D/left.ppm $D/right.ppm pano.ppm --version 4 --runs 5
```

`--version` selects V0-V4. `--runs` sets the number of timed runs after one warm-up. The program prints per-stage times and a JSON line for scripting.

## Limitations

- Scenes with reflective glass (`site4_challenging_glass`) yield too few inliers for a reliable homography in every version.
- The two images are processed one after the other. Pinned memory and two CUDA streams are the next step.
