# TODO – Phân công phần việc còn lại (Group 12)

Tài liệu này tách `CHECKLIST.md` thành **2 chuỗi việc**, mỗi người làm một chuỗi liền mạch.
Các quyết định `D1–D9` vẫn nằm ở `CHECKLIST.md` và được chốt riêng. Ở đây chỉ ghi chỗ nào **dùng** kết quả của quyết định; nếu chưa chốt thì cứ code theo phương án mặc định ghi trong ngoặc.

| | Người 1 – **Trần Danh Thiện** (`23127120`) | Người 2 – **Thiều Quang Vinh** (`23127143`) |
| --- | --- | --- |
| Phạm vi code | **Front-end**: Stage 1–3 (ảnh → keypoint + descriptor), chạy riêng cho từng ảnh | **Back-end**: Stage 4–6 (2 bộ feature → H → panorama) + harness, kiểm chứng, benchmark |
| Ý tưởng tối ưu dẫn dắt | V2 – Memory hierarchy · V4 – Streams cho 2 ảnh | V3 – Warp primitives/parallel patterns · tài nguyên thường trú GPU ở V4 |
| Báo cáo | Mục 3 (Methods), mục 5–6 phần S1–S3, slide/video phần tổng quan + tối ưu | Mục 4, 7, 8, 9, mục 5–6 phần S4–S6, README, slide/video phần demo + kết quả |

---

## 0. Hợp đồng giao tiếp giữa 2 người (chốt trước khi code – làm chung, ~1 buổi)

Mục đích: Người 1 xong **V1 front-end** là Người 2 cắm thẳng output đó vào back-end của mình để so sánh, không phải chờ hay sửa code của nhau.

### 0.1 Tách pipeline thành 2 nửa với cùng một kiểu dữ liệu ở giữa

Thêm vào `src/common.h`:

```cpp
// Output của Stage 1–3 cho MỘT ảnh, dạng host (dùng để dump/so sánh)
struct FeatureSet {
    std::vector<Keypoint>      kps;    // đã sort theo (level, score giảm, y, x)  ← D4
    std::vector<Descriptor256> descs;  // descs[i] ứng với kps[i]
};

// Cùng dữ liệu đó nhưng nằm trên GPU (SoA để coalesced)
struct DeviceFeatures {
    int n = 0;
    float *x, *y, *score, *angle; int *level;  // base-image coords
    uint32_t *desc;                            // n * 8 words
};
```

Thêm vào `src/versions.h` (mỗi version cài đặt đúng 2 hàm):

```cpp
// Người 1 sở hữu
void front_vN(const ImageRGB& img, const StitchConfig& cfg,
              DeviceFeatures& out, cudaStream_t s, StageTimings& t);   // S1–S3
// Người 2 sở hữu
void back_vN(const ImageRGB& a, const ImageRGB& b,
             const DeviceFeatures& fa, const DeviceFeatures& fb,
             const StitchConfig& cfg, StitchResult& r);                 // S4–S6
// Tiện ích dùng chung (Người 2 viết)
void download_features(const DeviceFeatures& d, FeatureSet& h);
void upload_features(const FeatureSet& h, DeviceFeatures& d);
```

V0 cũng được tách thành `front_v0` / `back_v0` (cùng kiểu `FeatureSet`) mà **không đổi kết quả**.

### 0.2 CLI cho phép ghép front và back của 2 version khác nhau

```
./stitch A.jpg B.jpg out.jpg --version 1                 # front V1 + back V1
./stitch A.jpg B.jpg out.jpg --version 1 --front 0       # front V0 + back V1  (Người 2 dùng khi Người 1 chưa xong)
./stitch A.jpg B.jpg out.jpg --version 0 --front 1       # front V1 + back V0  (Người 1 tự kiểm phần của mình)
./stitch A.jpg B.jpg out.jpg --version 1 --dump-features feats/site1_small_v1
        → ghi feats/site1_small_v1_A.feat, ..._B.feat (FeatureSet nhị phân)
```

### 0.3 Định dạng file `.feat` và tool so sánh

- `.feat` = header `{magic "FEAT", n, width, height}` + `n × Keypoint` + `n × Descriptor256`.
- `scripts/compare_features.py ref.feat test.feat` in ra: số keypoint mỗi bên, % keypoint của test trùng vị trí (≤ 0.5 px, cùng level) với ref, % descriptor giống hệt, Hamming trung bình trên các cặp trùng.
- `scripts/compare_result.py ref.json test.json ref.jpg test.jpg` in ra: sai số 4 góc của H, chênh lệch inlier, PSNR panorama. Ngưỡng PASS/FAIL lấy từ **D3** (mặc định: góc < 1 px ở small/medium, < 2 px ở large).

**Mốc M0:** 2 người cùng review và merge phần 0.1–0.3 (phần code do Người 2 viết, xem P2-1). Sau mốc này **không đổi chữ ký hàm** nếu chưa có cả 2 đồng ý.

---

## Người 1 – Thiện: chuỗi Front-end (S1 → S2 → S3), nối qua V1 → V2 → V4

Chuỗi liền mạch: dựng V1 S1–3 → đưa output cho Người 2 → profile → tối ưu bộ nhớ (V2) → chạy song song 2 ảnh (V4) → viết báo cáo cho đúng những phần đó.

- [ ] **P1-1. Kernel S1 (V1)** – `rgb2gray`, `blur_h`, `blur_v`, `downsample` cho 6 level, 1 thread/pixel, global memory, bảng Gaussian ở global.
  Tự kiểm: dump pyramid level 0..5 và so từng byte với V0 (cho phép lệch ±1 do làm tròn).
- [ ] **P1-2. Kernel S2 (V1)** – FAST-9 + Harris 5×5 → NMS 3×3 → compaction bằng `atomicAdd` → grid 8×5 top-K → IC orientation.
  Sau compaction **sort lại** theo khoá ở 0.1 để thứ tự trùng V0 (D4).
- [ ] **P1-3. Kernel S3 (V1)** – rBRIEF 1 thread/keypoint, bảng pattern ở global memory. Ghi ra `DeviceFeatures` (SoA).
- [ ] **P1-4. Kiểm chứng front V1** – chạy `--front 1 --version 0` và `--dump-features` trên 4 site × 3 độ phân giải + synthetic; `compare_features.py` so với V0 phải đạt ≥ 99% keypoint trùng và descriptor giống hệt trên các keypoint trùng.
- [ ] **🔔 Mốc M1 – BÀN GIAO:** commit + gửi Người 2 thư mục `feats/*_v1_*.feat` và báo cáo so sánh. Từ đây `--version 1` chạy được trọn pipeline GPU.
- [ ] **P1-5. Đo đạc front V1** – CUDA events cho S1/S2/S3 theo từng ảnh; chạy `nsys` (timeline) và `ncu` cho kernel nặng nhất (dự kiến `blur_*`, `fast9_harris`). Lưu vào `profiling/v1_front_*`. Dùng làm phần **a. Bottleneck** của V2.
- [ ] **P1-6. V2 front – Memory hierarchy** *(ý tưởng chính của V2, theo D1/D2)*:
  shared-memory tile + halo 3 px cho `blur_h/v` và `fast9_harris`; Gaussian weights + BRIEF pattern trong `__constant__`; có thể gộp `rgb2gray + blur_h` (kernel fusion).
  Kiểm lại bằng P1-4 (phải ra **đúng** output V1). Đo + `ncu` (memory throughput, global load giảm bao nhiêu).
- [ ] **P1-7. V3 front – áp ý tưởng V3 của Người 2 vào S2:** thay `atomicAdd` compaction bằng prefix-sum (warp `__ballot_sync` hoặc CUB) + top-K song song. Kiểm lại bằng P1-4.
- [ ] **P1-8. V4 front – Streams:** chạy `front_v4(imgA, streamA)` và `front_v4(imgB, streamB)` đồng thời, pinned host buffer cho ảnh vào. Ảnh `nsys` chứng minh 2 stream chồng nhau.
- [ ] **P1-9. Báo cáo phần của mình** – notebook mục 3 (Methods, rà lại), mục 5 & 6 cho S1–S3 (thread mapping, code chính, a–e cho V2/V4), trích dẫn nguồn tại chỗ dùng.
- [ ] **P1-10. Slide + video** – phần *Tổng quan & cách tiếp cận* (4–6') và *Tối ưu chính & bài học* (4–6').

## Người 2 – Vinh: chuỗi Back-end (hạ tầng → S4 → S5 → S6 → tổng hợp), nối qua V1 → V3 → V4

Chuỗi liền mạch: dựng hạ tầng ghép/so sánh → viết V1 S4–6 trên feature V0 → nhận feature V1 của Người 1 và kiểm chứng trọn pipeline → profile → tối ưu warp-level (V3) → dữ liệu thường trú GPU (V4) → benchmark cuối, notebook, README.

- [ ] **P2-1. Hạ tầng (mốc M0)** – làm toàn bộ mục 0: tách `run_v0` thành `front_v0`/`back_v0` (kiểm lại V0 cho ra y hệt output cũ), `FeatureSet`/`DeviceFeatures`, `upload/download_features`, đọc/ghi `.feat`, cờ `--front`, `--dump-features`; dispatch `--version` trong `main.cu`; bổ sung `kernel_ms`, `h2d_ms`, `d2h_ms`, `gpu_name` vào `RESULT_JSON`; viết `compare_features.py`, `compare_result.py`.
- [ ] **P2-2. Dump feature tham chiếu V0** – `feats/*_v0_*.feat` + `outputs_ref/*_v0.json/.jpg` cho 4 site × 3 độ phân giải + synthetic. Đây là input khi chạy back-end trong lúc chờ M1.
- [ ] **P2-3. Kernel S4 (V1)** – brute-force Hamming `__popc`, 1 thread/kp A, ratio test, ghi match qua atomic counter rồi sort theo `idx_a` cho ổn định.
- [ ] **P2-4. Kernel S5 (V1)** – RANSAC 1 thread/hypothesis + reduction chọn best; mẫu 4 điểm sinh sẵn trên host bằng `mt19937(42)` để khớp V0 (D4); DLT tất cả inlier + LM trên host hay GPU theo D5 (mặc định: host, ghi lý do).
- [ ] **P2-5. Kernel S6 (V1)** – gain compensation (reduction) + inverse bilinear warp + feathering, 1 thread/pixel output.
- [ ] **P2-6. Kiểm chứng back V1 độc lập** – chạy `--version 1 --front 0` (feature của V0), so với V0 bằng `compare_result.py`. Lúc này mọi sai lệch chắc chắn nằm ở S4–S6.
- [ ] **🔔 P2-7. Nhận bàn giao M1** – chạy `--version 1` (front V1 + back V1) và so với V0. Nhờ P2-6 đã PASS, lệch ở bước này chỉ có thể đến từ front → gửi kết quả `compare_features.py` cho Người 1 nếu cần sửa. **V1 hoàn tất** khi PASS cả 13 cặp.
- [ ] **P2-8. Profiling toàn pipeline V1** – `nsys` cả pipeline + `ncu` cho `bf_hamming_match`, `ransac_eval`, `warp_blend`. Viết đoạn ngắn "stage nào chiếm ưu thế ở V1" cho cả 2 người dùng làm phần **a. Bottleneck** (D2).
- [ ] **P2-9. V2 back – phần memory của S6:** warp đọc ảnh B qua `cudaTextureObject_t` (nội suy bilinear bằng phần cứng). Chạy chung với front V2 của Người 1.
- [ ] **P2-10. V3 back – Warp primitives** *(ý tưởng chính của V3)*: S4 tile descriptor B vào shared memory + warp-shuffle giữ top-2; S5 1 warp/hypothesis, đếm inlier bằng `__ballot_sync` + `__popc`. Kiểm bằng P2-6 rồi P2-7.
- [ ] **P2-11. V4 back – dữ liệu thường trú GPU:** không có D2H ở giữa các stage, cấp phát buffer 1 lần ngoài vòng `--runs` (D6), pinned cho panorama ra.
- [ ] **P2-12. Benchmark cuối** – 1 cell chạy mọi version × 4 site × 3 độ phân giải **trong cùng 1 phiên Colab**, in tên GPU; bảng speedup so với V0 và so với version trước; biểu đồ; breakdown theo stage của bản nhanh nhất.
- [ ] **P2-13. Notebook + gói nộp** – dựng notebook Final (cell build thêm các file `.cu` và `-arch=sm_75`, bỏ cell mount Drive bị lặp, điền link dataset, đảm bảo Run all chạy được); viết mục 4, 7, 8 (gallery + failure case), 9, 10; ghép phần của Người 1 vào; `README.md`; xuất PDF; đóng gói.
- [ ] **P2-14. Slide + video** – phần *Demo chạy code* (6–9') và *Kết quả & phân tích hiệu năng* (6–9'); upload YouTube (Unlisted), dán link vào notebook + README.

---

## Thứ tự phụ thuộc

```
           M0 (P2-1, review chung)
          /                        \
 Người 1: P1-1 → P1-2 → P1-3 → P1-4 ──🔔M1──→ P1-5 → P1-6 → P1-7 → P1-8 → P1-9 → P1-10
                                       │                ↑        ↑
 Người 2: P2-2 → P2-3 → P2-4 → P2-5 → P2-6 → P2-7 → P2-8 ┘ → P2-9 → P2-10 → P2-11 → P2-12 → P2-13 → P2-14
```

- Trước M1, Người 2 **không phải chờ**: back-end chạy bằng feature V0 (`--front 0`).
- Sau M1, mỗi version là front của Người 1 + back của Người 2 ghép bằng cùng một `--version N`. Mỗi người tự kiểm nửa của mình bằng `--front` hoặc file `.feat` trước khi ghép.
- Khi ghép mà sai: chạy `--front <version cũ>` để biết ngay lỗi nằm ở nửa nào.

## Quy ước chung

- Mỗi task 1 nhánh git `p1-xx` / `p2-xx`; người kia review trước khi merge vào `main`.
- Không sửa file của người kia: Người 1 sở hữu `src/front_v*.cu`, Người 2 sở hữu `src/back_v*.cu`, `src/main.cu` và `scripts/`. `common.h`/`versions.h` chỉ đổi khi cả 2 đồng ý.
- Mọi số liệu đưa vào báo cáo phải lấy từ output cell của notebook.
- Cuối dự án, mỗi người đọc lại toàn bộ code của người kia (để trả lời vấn đáp).
