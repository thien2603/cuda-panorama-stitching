# CHECKLIST – Hoàn thiện đồ án cuối kỳ (Group 12)

So sánh hiện trạng `src/` + `Group12_Midterm.ipynb` với `SUBMISSION_FULL.md` (kiểm tra ngày 2026-12-09).

## Hiện trạng tóm tắt

| Hạng mục | Yêu cầu | Hiện trạng |
| --- | --- | --- |
| Dataset | ≥3 site chuẩn + ≥1 cặp khó, 3 độ phân giải 16:9 | ✅ Đủ (`site1..3` + `site4_challenging_glass`, small/medium/large) + cặp synthetic có ground truth |
| V0 Sequential | C++ đơn luồng, đo bằng `std::chrono` | ✅ `src/v0_orb_stitch.cpp` đầy đủ 6 stage |
| V1 Basic CUDA | Mọi stage chạy trên GPU | ❌ Chưa có file `.cu` nào; `main.cu` trả lỗi khi `--version != 0` |
| V2, V3 (≥2 bản tối ưu) | Mỗi bản 1 ý tưởng chính, có profiling | ❌ Chưa có (chỉ có kế hoạch V2–V4 trong notebook mục 3.7) |
| CLI `./stitch ... --version N [--runs N]` | Một chương trình cho mọi version | ⚠️ Có khung, chỉ chạy V0 |
| Đo GPU bằng CUDA events, H2D/D2H, kernel time | | ⚠️ Có `CudaTimer` và field `h2d/d2h_transfer_ms` nhưng chưa dùng |
| Notebook cuối kỳ (10 mục) | | ⚠️ Mới là bản Midterm |
| README.md | Setup, build, run, phần cứng, output | ❌ Chỉ có 1 dòng tiêu đề |
| PDF notebook, slide, video YouTube (20–30') | | ❌ Chưa có |

---

## A. CÁC QUYẾT ĐỊNH CẦN CHỐT (không cần code)

> Phần này là việc của nhóm thảo luận/chốt. Phần B có thể bắt đầu ngay theo kế hoạch đã ghi trong notebook mục 3.7; nếu quyết định khác kế hoạch thì chỉ cần sửa lại hạng mục tương ứng ở B.

- [ ] **D1. Số lượng & nội dung các bản tối ưu.** Giữ roadmap V2 (memory hierarchy: shared-mem tiling + `__constant__` + texture), V3 (warp primitives + prefix-sum compaction + tiled matching), V4 (streams + pinned + dữ liệu thường trú GPU)? Yêu cầu tối thiểu chỉ là 2 bản (V2, V3). Lưu ý luật: *mỗi version chỉ 1 ý tưởng chính* → V2/V3 hiện đang gom nhiều kỹ thuật, cần chốt "ý tưởng chính" của mỗi bản là gì.
- [ ] **D2. Thứ tự tối ưu phải dựa trên bottleneck đo được.** Sau khi có số liệu V1 (Nsight), chốt lại thứ tự V2/V3/V4 theo stage chiếm thời gian lớn nhất của V1 (không phải của V0).
- [ ] **D3. Tiêu chí "kết quả nhất quán với V0".** Chốt ngưỡng cụ thể, ví dụ: sai số 4 góc của H so với V0 < 1 px (hoặc < 2 px ở Large), số inlier lệch ≤ x%, PSNR panorama so với V0 ≥ y dB.
- [ ] **D4. Cách giữ tính tất định (determinism) giữa CPU và GPU:**
  - RANSAC: V0 dùng `std::mt19937(seed=42)` lấy mẫu tuần tự. GPU sẽ (a) sinh sẵn 2000×4 chỉ số trên host bằng đúng RNG đó rồi upload, hay (b) dùng PRNG theo `iter_id` (khi đó V0 cũng phải đổi theo để so sánh công bằng)?
  - Top-K keypoint: compaction bằng atomics làm thứ tự không ổn định → có sort lại theo (score, y, x) để khớp V0 không?
- [ ] **D5. Phần nào được phép ở lại host trong V1** (ví dụ LM refinement 15 bước, DLT trên toàn bộ inlier, tính bounding box canvas). Yêu cầu nói "every stage runs on the GPU" → cần ghi lý do trong notebook nếu giữ phần nhỏ trên CPU.
- [ ] **D6. Phạm vi đo "end-to-end"**: có tính `cudaMalloc`/`cudaFree` không, hay cấp phát 1 lần ngoài vòng `--runs`? Phải thống nhất cho mọi version.
- [ ] **D7. Ảnh "provided"**: đề yêu cầu gallery gồm *ảnh được cung cấp* và ảnh của nhóm — kiểm tra lại với GV/Moodle có bộ ảnh cung cấp không; nếu có thì bổ sung vào benchmark/gallery.
- [ ] **D8. Phân công cuối kỳ**: bảng đóng góp phải chia **theo stage và theo version** (hiện chỉ có kế hoạch, cần cập nhật theo thực tế).
- [ ] **D9. Nội dung & phân vai video/slide** (4 phần: tổng quan 4–6', demo 6–9', kết quả 6–9', tối ưu & bài học 4–6').

---

## B. VIỆC CODE

### B1. Hạ tầng chung (`src/`)
- [ ] Tách vòng benchmark trong `main.cu` thành hàm chung nhận con trỏ hàm `run_vN`, bỏ lỗi "version not implemented", dispatch theo `--version 0..N`.
- [ ] Khai báo `run_v1 … run_vN` trong `src/versions.h`; mỗi version 1 file `src/v1_*.cu`, `src/v2_*.cu`, … (bản sau kế thừa bản trước).
- [ ] Warm-up GPU (context + lần launch đầu) trước các lần đo — đã có warm-up gọi pipeline, kiểm lại cho GPU.
- [ ] Đo từng stage bằng `cudaEventRecord/ElapsedTime`; điền `h2d_transfer_ms`, `d2h_transfer_ms`; tách **tổng kernel time** riêng với end-to-end.
- [ ] In thêm dòng "Total Kernel Time" và cột min cho transfer (hiện in cứng `0.0`); thêm `kernel_ms`, `h2d_ms`, `d2h_ms`, `gpu_name` vào `RESULT_JSON`.
- [ ] Đưa bảng mẫu BRIEF (`get_brief_pattern`) và trọng số Gaussian lên GPU (global ở V1, `__constant__` ở bản tối ưu).
- [ ] Thêm cờ `--dump-kp`/`--save-h` (đã có `--save-h`) để so sánh trung gian giữa V0 và GPU khi debug.

### B2. V1 – Basic CUDA (1 thread / pixel, keypoint, match; global memory)
- [ ] S1: kernel `rgb2gray`, `blur_h`, `blur_v`, `downsample` cho 6 level pyramid.
- [ ] S2: kernel FAST-9 + Harris 5×5, NMS 3×3, compaction (atomics), grid 8×5 top-K, IC orientation.
- [ ] S3: kernel rBRIEF 256-bit, 1 thread/keypoint.
- [ ] S4: kernel brute-force Hamming (`__popc`) + ratio test, 1 thread/kpA.
- [ ] S5: kernel RANSAC 1 thread (hoặc block)/hypothesis + reduction chọn best; DLT/LM theo quyết định D5.
- [ ] S6: kernel gain compensation (reduction) + inverse bilinear warp + feathering, 1 thread/output pixel.
- [ ] Kiểm tra lỗi CUDA (`CUDA_CHECK`) sau mỗi launch; xử lý trường hợp < 4 match / H suy biến giống V0.

### B3. Các bản tối ưu V2, V3 (, V4)
- [ ] Profile V1 bằng `nsys` (timeline) và `ncu` (kernel nặng nhất) trên Colab → lưu text/screenshot vào `profiling/`.
- [ ] Cài đặt từng bản theo D1/D2, mỗi bản giữ tối ưu của bản trước.
- [ ] Profile lại mỗi bản để có bằng chứng cho bản kế tiếp.
- [ ] Nếu bản nào chậm hơn bản trước: giữ lại và ghi lý do (không xoá).

### B4. Kiểm chứng
- [ ] Script/cell so sánh mọi version với V0 theo tiêu chí D3 (corner error của H, inliers, PSNR/diff ảnh) trên cả 4 site × 3 độ phân giải + synthetic GT.
- [ ] Chạy `--unit-test-ransac` cho RANSAC GPU (hoặc thêm test tương đương cho kernel GPU).

### B5. Notebook cuối kỳ (đổi tên, vd. `Group12_Final.ipynb`)
- [ ] Sửa tiêu đề "Midterm" → Final; cập nhật `scripts/build_notebook.py` nếu vẫn sinh notebook bằng script.
- [ ] Cell build: thêm các file `.cu` mới vào lệnh `nvcc` (hiện hard-code `main.cu v0_orb_stitch.cpp stb_impl.cpp`), thêm `-arch` phù hợp T4 (`sm_75`).
- [ ] Bỏ cell mount Drive bị lặp (cell 2 và cell 4); đảm bảo **Run all trên Colab GPU mới** chạy hết không cần thao tác tay (ngoài upload dataset).
- [ ] Thay placeholder `<INSERT_GOOGLE_DRIVE_LINK_TO_Group12_Dataset.zip>` ở mục Dataset bằng link thật.
- [ ] Đủ 10 mục bắt buộc:
  1. [ ] Team info + bảng đóng góp theo stage & version (D8)
  2. [ ] Introduction
  3. [ ] Chosen methods + tham số (đã có, rà lại)
  4. [ ] V0: design, code, panorama, per-stage timing, stage chiếm ưu thế (đã có, chạy lại cùng session)
  5. [ ] V1: mapping thread/block, code, verify vs V0, timing, speedup
  6. [ ] Mỗi V2, V3…: a. Bottleneck (profiling) · b. Idea · c. Implementation · d. Result (verify, speedup vs V0 & vs bản trước) · e. Analysis
  7. [ ] Bảng speedup + biểu đồ mọi version × mọi độ phân giải; breakdown per-stage của bản tốt nhất
  8. [ ] Gallery panorama (ảnh nhóm + ảnh cung cấp nếu có, D7) + ít nhất 1 failure case có giải thích
  9. [ ] Conclusion: bài học, hạn chế, hướng tiếp
  10. [ ] References + khai báo AI (cập nhật cho phần CUDA); trích dẫn nguồn ngay tại chỗ dùng code/ý tưởng bên ngoài
- [ ] Mọi version đo **trong cùng 1 phiên Colab, cùng GPU**, in tên GPU kèm mỗi kết quả; trung bình ≥5 lần, báo cả min.
- [ ] Mọi con số trong markdown phải đến từ output cell (rà các số hard-code như 86.3%, 48.5%, 1.90× ở mục 3.7 – sẽ lệch khi chạy lại).
- [ ] Lưu notebook **kèm toàn bộ output**.

### B6. Gói nộp
- [ ] `README.md`: dependencies, CUDA version, lệnh build (nvcc/g++), lệnh chạy ví dụ cho từng version, yêu cầu phần cứng (GPU, VRAM), output mong đợi, link video YouTube.
- [ ] Xuất notebook ra PDF.
- [ ] Slide thuyết trình.
- [ ] Video 20–30' trên YouTube (Unlisted); chèn link vào notebook + README.
- [ ] Đóng gói source (`src/`, `scripts/`, README) – không kèm `build/`, `outputs/` thừa, file HTML OpenCV tham khảo.
- [ ] Cả 2 thành viên đọc hiểu được toàn bộ code (bảo vệ vấn đáp).
