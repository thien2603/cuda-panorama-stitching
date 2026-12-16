# CSC14120 – GPU-Accelerated Panorama Image Stitching (`V0`–`V4`)

**Group 12:** Trần Danh Thiện (`23127120`), Thiều Quang Vinh (`23127143`)  
**Dataset:** [Group12_Dataset](https://drive.google.com/file/d/1-l7cP-h0C1InRZH8OG9RyjPxz5yThUii/view?usp=sharing)  
**Presentation Video (YouTube Unlisted):** `<INSERT_YOUTUBE_UNLISTED_LINK>`

---

## 1. Setup Instructions

- **CUDA & Compiler (`./stitch`):**
  - **CUDA Toolkit:** CUDA 12.x (`nvcc`).
  - **C++ Compiler:** `g++` with C++17 support (e.g., `g++-12` on Linux / WSL2 / Google Colab).
  - **External C++ Libraries:** **None** (100% self-authored C++17/CUDA; built-in binary PPM `P6` reader/writer).
- **Notebook & PPM Conversion (`Group12_Final_Report_T4.ipynb`):**
  - **Python 3.10+** with `numpy`, `pandas`, `matplotlib`, `Pillow` (preinstalled on Google Colab).
  - **Google Colab:** Open `Group12_Final_Report_T4.ipynb` on a GPU runtime (Tesla T4) and click **Runtime → Run all** (the setup cells clone this public repo, unzip `Group12_Dataset.zip` and convert the `.jpg` pairs to `.ppm`; no manual file upload needed).

---

> **Stages 1–3 (branch `s123-v0-v4-t4`).** Every version runs the midterm V0 front-end
> (6-level pyramid, FAST-9 + Harris, 8×5 grid Top-K, rotated BRIEF 256) from `src/vfront/`:
> `midterm_cpu.h` is V0, `front.cu` holds the CUDA V1–V4 front-ends (V1 basic, V2 grid size,
> V3 divergence, V4 fused Stage 1). `--version N` runs front VN + back VN; `--levels` and
> `--detector` no longer change Stages 1–3. Measurements: `Group12_Kich_ban_V0_V3_T4.md`.

> **Final report notebook:** `Group12_Final_Report_T4.ipynb` (structure of Section 5.2 of the
> assignment; all outputs saved from a Run-all on Colab Tesla T4). It clones this repository,
> builds `./stitch` and the Stage 1-3 benchmark `final_s123/s123.cu`, then measures V0-V4.

## 2. Compilation Commands

All versions (`V0`–`V4`) compile into one binary (`./stitch`):

```bash
# Google Colab (Tesla T4, sm_75)
nvcc -O3 -std=c++17 -arch=sm_75 -Isrc \
  src/main.cu src/v0/*.cpp src/v1/*.cu src/v2/*.cu src/v3/*.cu src/v4/*.cu src/vfront/*.cu src/test/*.cu \
  -o stitch

# Local GPU (replace sm_86 with your GPU's compute capability, e.g., sm_75 / sm_86 / sm_89)
nvcc -O3 -std=c++17 -arch=sm_86 -Isrc \
  src/main.cu src/v0/*.cpp src/v1/*.cu src/v2/*.cu src/v3/*.cu src/v4/*.cu src/vfront/*.cu src/test/*.cu \
  -o stitch
```

---

## 3. Execution Instructions & Benchmarking

### Command Line

```bash
./stitch <left_image> <right_image> <output_image> --version <0|1|2|3|4> [--runs N]
```

- **Input:** Two RGB images in binary PPM (`P6`) format (Image B is warped onto Image A's frame). To convert `.jpg` dataset images to `.ppm` once on CLI:
  ```bash
  python3 -c 'import glob,os; from PIL import Image
  for p in sorted(glob.glob("dataset/prepared/**/*.jpg", recursive=True)):
      im = Image.open(p).convert("RGB")
      open(os.path.splitext(p)[0]+".ppm","wb").write(f"P6\n{im.width} {im.height}\n255\n".encode()+im.tobytes())'
  ```
- **Output:** The stitched panorama image (`<output_image>`).
- **`--version <0|1|2|3|4>`:** `0` = Sequential CPU, `1` = Basic CUDA, `2` = Memory Hierarchy, `3` = Algorithmic Parallelism, `4` = Pipeline-Level.
- **`--runs N`:** Repeat the pipeline `N` timed runs after 1 warm-up run and report average & minimum times (default `5`).

### Example Commands

```bash
# Sequential CPU baseline (V0), default 5 timed runs after 1 warm-up
./stitch dataset/prepared/site1_outdoor/medium/left.ppm \
         dataset/prepared/site1_outdoor/medium/right.ppm \
         pano_v0.ppm --version 0 --runs 5

# Best optimized CUDA version (V4) on 4K pair
./stitch dataset/prepared/site1_outdoor/large/left.ppm \
         dataset/prepared/site1_outdoor/large/right.ppm \
         pano_v4.ppm --version 4 --runs 5

# Optional Nsight Systems profiling (for profiling evidence)
nsys profile --stats=true ./stitch \
  dataset/prepared/site1_outdoor/medium/left.ppm \
  dataset/prepared/site1_outdoor/medium/right.ppm \
  pano_v4.ppm --version 4 --runs 1
```

### Measurement Protocol
- **GPU timing (`V1`–`V4`):** CUDA events (`cudaEventRecord`, `cudaEventElapsedTime`) per stage and transfer.
- **CPU timing (`V0`):** `std::chrono::high_resolution_clock`.
- **Warm-up & Repetition:** 1 excluded warm-up run + `N = 5` timed runs (average and minimum reported); disk I/O excluded.
- **Fair Comparison:** Run all versions (`V0`–`V4`) on the same GPU in the same Colab session via `Group12_Final_Report_T4.ipynb` (GPU name is printed with every result).

---

## 4. Hardware Requirements

- **GPU:** NVIDIA CUDA-capable GPU with Compute Capability ≥ `sm_60` (e.g., Google Colab NVIDIA Tesla T4 `sm_75` 15 GB, or local RTX 3070 `sm_86` 8 GB).
- **VRAM:** ≥ 4 GB recommended for 4K (`3840×2160`) stitching.
- **System RAM:** ≥ 8 GB.

---

## 5. Expected Outputs

1. **Output Panorama (`<output_image>`):** Stitched binary PPM (`P6`) image (`V1`–`V4` match `V0` with `0.0000 px` corner error and identical inlier count; low-inlier failure pairs such as `site4_challenging_glass` at 1080p/4K are safely rejected).
2. **Console Performance Report (example format):**
   ```text
   ==================================================================
   CSC14120 Panorama Stitcher — Front V4 / Back V4 | Runs: 5 (after 1 warmup)
   Device   : <GPU Name (SM X.Y, VRAM)>
   Input A  : 1920x1080 | Input B: 1920x1080 | Output: <W>x<H>
   Features : kpA=4000, kpB=4000, good_matches=..., inliers=... (OK)
   ------------------------------------------------------------------
   Stage                            Avg (ms)   Min (ms)    Share
   ------------------------------------------------------------------
   1. Preprocessing (Pyramid)            ...        ...      ...%
   2. Keypoint Detection                 ...        ...      ...%
   3. Descriptor Extraction              ...        ...      ...%
   4. Feature Matching                   ...        ...      ...%
   5. Homography (RANSAC+DLT)            ...        ...      ...%
   6. Warping & Blending                 ...        ...      ...%
   ------------------------------------------------------------------
   Total Kernel Time                     ...        ...      ...%
   H2D Transfer                          ...        ...      ...%
   D2H Transfer                          ...        ...      ...%
   H2D + D2H Transfer                    ...        ...      ...%
   End-to-End (excl. disk I/O)           ...        ...   100.00%
   ==================================================================
   ```
   *(Followed by a single-line JSON record of the same metrics for automated notebook benchmarking; exact GPU timings and speedup tables vs. `V0` and vs. previous version are generated in `Group12_Final_Report_T4.ipynb` on the target Colab GPU.)*
