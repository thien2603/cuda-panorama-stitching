# Kết quả V0 → V4 · Stage 1–3 · Tesla T4 (Colab)

**Nhóm 12 · Phần Thiện · Stage 1–3**

Mọi con số dưới đây lấy từ output của [Group12_S123_V0_V3_T4.ipynb](Group12_S123_V0_V3_T4.ipynb). Lượt chạy: Colab, **Tesla T4** (sm_75, 40 SM, L2 4 MB), CUDA 13.0, ngày 16/12/2026. Bản có output được lưu trong Google Drive của bạn. Mã nguồn: [final_s123/](final_s123/).

## 0. Cách đo

- **Thuật toán:** V0 giữa kỳ, giữ nguyên ở mọi version. Pyramid 6 tầng · FAST-9 + Harris · NMS 3×3 · lưới 8×5 · 4.000 điểm/ảnh · BRIEF xoay 256 bit.
- **Dữ liệu:** 4 cảnh × 3 độ phân giải. Thời gian tính **ms/cặp ảnh**, lấy trung bình 4 cảnh.
- **V0:** đo bằng `std::chrono`, 1 lượt làm nóng + 5 lượt đo.
- **V1–V3:** đo bằng CUDA events, 1 lượt làm nóng + 7 lượt đo. Ba version chạy **xen kẽ trong cùng một tiến trình**, thứ tự xoay vòng mỗi lượt. Lý do: lượt chạy thử đầu tiên cho thấy cùng một kernel đo cách nhau vài phút lệch tới 25–40%. Xung nhịp SM được ghi trước và sau khi đo: đều 1590 MHz, không bị giảm xung.
- **Bộ nhớ GPU** cấp phát một lần trước khi đo, giống nhau cho V1–V3.
- **Kiểm tra đúng: 72/72 MATCH.** So với V0, ảnh 6 tầng pyramid, vị trí/tầng điểm và **mọi bit descriptor** trùng hoàn toàn. Góc lệch tối đa **1 ulp** ở 16–18% số điểm: hai bên tính `atan2` trên cùng một cặp moment nguyên, nhưng hàm `atan2f` của glibc và `atan2` double trên GPU làm tròn khác nhau ở bit cuối. Lệch này không đổi bit descriptor nào.

## 1. Kết quả tổng (ms/cặp, T4)

| Size | V0 | V1 | V2 | V3 | V1/V0 | V2/V1 | V3/V2 | V3 so với V0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 720p | 235,40 | 19,72 | **1,88** | 2,10 | 11,9× | **10,5×** | 0,90× | 112× |
| 1080p | 472,78 | 26,13 | **3,04** | 3,29 | 18,1× | **8,6×** | 0,92× | 144× |
| 4K | 1.425,91 | 28,06 | **7,85** | 8,42 | 50,8× | **3,6×** | 0,93× | 169× |

**V2 là bản nhanh nhất:** gấp 125×, 156× và 182× V0 ở 720p, 1080p và 4K. **V3 chậm hơn V2 7–11%**. Mục 4 giải thích nguyên nhân bằng số đo.

Thời gian đầu–cuối ở 4K (gồm chép dữ liệu, V2) là 18,75 ms. Trong đó, chép ảnh RGB lên GPU (H2D) mất **10,64 ms, chiếm 57%**.

---

## 2. V1 · Basic CUDA

### 2.1. Chọn block cho kernel theo pixel: khảo sát trên cùng phiên T4

Đây là tổng các kernel theo pixel, 4K, xen kẽ 6 cấu hình:

| Block | Luồng | Tổng kernel theo pixel |
|---|---:|---:|
| **32×4** | 128 | **5,900 ms** |
| 32×8 | 256 | 6,243 |
| 16×8 | 128 | 6,625 |
| 16×16 | 256 | 6,978 |
| 32×16 | 512 | 6,983 |
| 8×8 | 64 | 8,284 |

32×4 nhanh hơn 16×16 **15,4%**. Lý do kiểm chứng bằng ncu: số sector trung bình mỗi lệnh truy cập bộ nhớ toàn cục.

| Kernel | Đọc 16×16 → 32×4 | Ghi 16×16 → 32×4 |
|---|---:|---:|
| `rgb_to_gray` | 4,00 → **3,00** | 2,00 → **1,00** |
| `gaussian_blur_h` | 1,94 → 1,45 | 4,64 → 4,31 |
| `gaussian_blur_v` | 2,82 → 2,65 | 2,37 → **1,39** |
| `harris_response` | 2,48 → **1,53** | 4,64 → 4,31 |
| `downsample` | 2,96 → 2,07 | 2,56 → 1,60 |

Kết quả khớp đúng lý thuyết sector 32 B:
- **Ghi ảnh xám:** 16×16 cần đúng 2 sector/lệnh, 32×4 cần đúng 1.
- **Đọc RGB:** mỗi pixel 3 byte, nên 32×4 đọc 96 B = 3 sector, còn 16×16 cần 4.
- **Ghi `float`** (`blur_h`, `harris`): hầu như không đổi, vì 16 luồng × 4 B đã đủ trọn sector.

Occupancy thật của các kernel theo pixel đều **100%** (8 block/SM, 10–46 thanh ghi/luồng). Vì vậy khác biệt giữa các block đến từ cách truy cập bộ nhớ, không phải từ occupancy.

### 2.2. Nút thắt V1: grid quá nhỏ

Thời gian từng kernel V1 (ms/cặp):

| Size | Top-K | Còn lại | Top-K chiếm |
|---|---:|---:|---:|
| 720p | 17,57 | 2,15 | **89%** |
| 1080p | 22,93 | 3,21 | **88%** |
| 4K | 19,89 | 8,18 | **71%** |

Số đo ncu (site1 4K, trung bình mỗi lần chạy kernel):

| Kernel | Grid × block | Warp hoạt động | Thời gian/lần |
|---|---|---:|---:|
| `topk_cell_select_v1` (1 luồng/ô) | 8 × 32 | **3,1%** | 5,71 ms |
| `topk_level_merge_v1` (1 luồng/tầng) | 1 × 32 | **3,1%** | 6,57 ms |
| `ic_orientation_scatter_v3` (1 luồng/điểm) | 66 × 128 | 12,4% | 0,188 ms |
| `rbrief_describe_v1` (1 luồng/điểm) | 21,5 × 128 | 12,1% | 0,420 ms |

**Lý do phần cứng:**
- **Top-K:** chỉ có 240 luồng = 8 warp, trong khi T4 có 40 SM × 32 = 1.280 khe warp. Mỗi luồng còn duyệt tuần tự cả ô của mình. Thời gian Top-K gần như không đổi theo độ phân giải, vì số điểm luôn ≤ 4.000.
- **Hàm merge:** dùng 146 thanh ghi/luồng và tràn 320 B ra local memory.
- **Orientation và BRIEF:** grid nhỏ, chỉ khoảng 12% khe warp hoạt động.

---

## 3. V2 · Đổi đơn vị công việc theo điểm và đặt dữ liệu đúng tầng bộ nhớ

**Thay đổi:**
- **Top-K:** bitonic sort + rank merge, 1 block 512 luồng/ô.
- **Orientation và BRIEF:** 1 warp/điểm. Orientation cộng moment bằng `__shfl_down_sync`; BRIEF tạo từng word bằng `__ballot_sync`, 8 cặp mẫu của mỗi lane nằm trong thanh ghi.
- **Trọng số Gaussian:** chuyển vào `__constant__`.
- **Số điểm:** giữ trên GPU, không chép về CPU.

| Kernel (ncu) | V1: warp hoạt động, thời gian | V2: warp hoạt động, thời gian |
|---|---|---|
| Top-K | 3,1%; 5,71 + 6,57 ms/lần | bitonic **88,3%**, 0,037 ms; merge 25,9%, 0,061 ms; canonical 49,8%, 0,066 ms |
| Orientation | 12,4%; 0,188 ms | **87,0%**; 0,138 ms (1,36×) |
| BRIEF | 12,1%; 0,420 ms | **90,6%**; 0,122 ms (3,43×) |

| ms/cặp | V1 → V2 |
|---|---|
| Top-K 4K | 19,89 → **0,248** (80×) |
| Orientation 4K | 0,231 → 0,179 |
| BRIEF 4K | 0,509 → 0,227 |
| Gaussian H + V 4K (thêm constant) | 3,272 → 2,945 (−10%) |

**Vì sao V2/V1 giảm dần theo độ phân giải (10,5× → 3,6×)?** Top-K không phụ thuộc số pixel, nên chiếm tỉ trọng lớn nhất ở 720p. Ở 4K, phần theo pixel lớn hơn mà V2 không đụng tới.

**Số luồng/block của kernel warp/điểm** (khảo sát xen kẽ, 4K): 64 → 512 luồng cho cùng ~0,371–0,378 ms. Chỉ 32 luồng chậm hơn (Orientation 0,195 ms), vì block 32 luồng chạm trần 16 block/SM, chỉ còn 50% occupancy. Notebook chọn 128.

**Nút thắt mới sau V2 ở 4K:** S1 4,42 ms (56%) và phát hiện điểm `harris_response` 1,69 ms.

---

## 4. V3 · Thử bỏ phân kỳ trong FAST + Harris: chậm hơn, và vì sao

**Giả thuyết:** trong một warp, chỉ lane là góc FAST mới chạy Harris 5×5, nên các lane còn lại chờ. V3 tách kernel thành 2 pass: nén ứng viên bằng `__ballot_sync` (1 atomic/warp), rồi chạy Harris dày đặc, mỗi luồng một ứng viên. NMS gộp atomic theo nhóm lane cùng ô (`__match_any_sync`).

### 4.1. Số đo phủ định giả thuyết

**Bộ đếm `--stats`** (trung bình 8 ảnh 4K, tầng 0):

| Chỉ số | Giá trị |
|---|---:|
| Tỉ lệ pixel là góc *p* | **0,4%** |
| Warp có ít nhất 1 góc | **4,1%** |
| Lane làm việc trong đoạn Harris | 2,64/32 |

Khi có chạy Harris thì phân kỳ rất nặng, đúng như lý thuyết: chỉ 2,64/32 lane làm việc. Nhưng chỉ **4,1% số warp** đi vào đoạn đó.

**ncu, toàn kernel `harris_response_v1` (V2):**

| Chỉ số | Giá trị |
|---|---:|
| Luồng hoạt động mỗi lệnh | **30,43/32** |
| Nhánh đồng nhất | 99,1% |
| Warp hoạt động | 80,9% |

Vì vậy, xét trên toàn kernel, phân kỳ chỉ tốn khoảng 5% lane. Theo ngưỡng đã đặt trong kịch bản (< 16/32), phân kỳ **không** phải nút thắt.

### 4.2. Vì sao V3 chậm hơn

| ms/cặp, 4K | V2 | V3 |
|---|---:|---:|
| Phát hiện | `harris_response` **1,686** | memset **0,822** + `fast_compact` 1,320 + `harris_dense` 0,191 = **2,333** |
| NMS | 1,075 | 1,078 |

- **Phần tiết kiệm có thật nhưng nhỏ:** Harris dày đặc chỉ còn 0,191 ms, đạt 31,6/32 lane hoạt động và 100% nhánh đồng nhất.
- **Chi phí mới vượt phần tiết kiệm:** V2 ghi bản đồ điểm số (giá trị 0 cho pixel không phải góc) ngay trong cùng kernel, bằng lệnh ghi liền nhau. V3 phải xóa bản đồ bằng một lệnh `cudaMemset` riêng cho mỗi tầng. Lệnh này tốn **0,822 ms** để ghi lại toàn bộ bản đồ `float` qua DRAM, vì bản đồ 4K tầng 0 rộng 33 MB, gấp 8 lần L2 4 MB.
- **Nếu không tính memset:** FAST + Harris của V3 là 1,511 ms, nhanh hơn V2 khoảng 10%. Nhưng phần lợi này không bù được chi phí xóa bản đồ.
- **NMS gộp atomic gần như không đổi** (1,075 → 1,078 ms), vì sau NMS chỉ còn vài trăm đến vài nghìn điểm. Atomic không phải nút thắt.

**Kết luận V3:** phân kỳ có thật trong đoạn Harris (2,64/32 lane), nhưng đoạn này chỉ chiếm 4% số warp, vì *p* quá nhỏ với ngưỡng FAST 14. Bỏ phân kỳ không đáng với chi phí thêm một lượt ghi DRAM. Đây là kết quả âm, được giải thích bằng số đo.

---

## 5. V4 · Giảm lưu lượng DRAM vượt quá L2

Mục 12 của notebook, thêm vào cuối notebook đã chạy và chạy trên cùng phiên T4. Hai nút thắt đo được ở V2/V3 có chung một nguyên nhân: **dữ liệu trung gian `float` lớn hơn L2 4 MB nên phải đi qua DRAM**.

1. **Gộp Stage 1.** Một kernel làm gray/downsample + Gaussian ngang + dọc.
   - **Cấu hình:** block 32×8 luồng, mỗi luồng tính 4 hàng, nên mỗi block ra ô 32×32 pixel.
   - **Shared memory:** tile ảnh 38×38 byte và kết quả lượt ngang 38×32 `float`, tổng **6.320 B/block**.
   - **Occupancy:** 46–47 thanh ghi/luồng, 4 block/SM, **100%**.
   - **Kết quả:** bộ đệm `tmp` không còn đi ra DRAM.
2. **FAST tự ghi 0** vào bản đồ điểm số cho pixel không phải góc, nên bỏ được `cudaMemset` của V3.

**Kiểm tra đúng:** 96/96 MATCH với V0 (V1–V4), V4 trùng từng bit.

### 5.1. Kết quả: V1–V4 đo xen kẽ trong cùng một tiến trình (mục 12.1)

| Size | V0 | V1 | V2 | V3 | **V4** | V4/V2 | V4/V0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 720p | 235,40 | 11,32 | 1,27 | 1,41 | **1,18** | **1,08×** | 199× |
| 1080p | 472,78 | 16,67 | 2,11 | 2,31 | **1,80** | **1,18×** | 263× |
| 4K | 1.425,91 | 22,37 | 6,61 | 7,21 | **5,01** | **1,32×** | 285× |

V1–V3 ở bảng này nhanh hơn bảng mục 1, vì đây là một lượt đo khác trên cùng loại GPU. Chỉ so sánh các version **trong cùng một bảng**. Tỉ lệ giữa các version vẫn giữ: V2 nhanh hơn V1 3,4–8,9×, còn V3 chậm hơn V2 khoảng 8–11%.

### 5.2. V4 nhanh hơn V2 nhờ đâu

| ms/cặp, 4K | V2 | V4 | Ghi chú |
|---|---:|---:|---|
| **Stage 1** | 3,718 (gray 0,326 + down 0,849 + blurH 1,277 + blurV 1,266) | **1,963** (một kernel gộp) | **1,89× nhanh hơn** |
| Phát hiện điểm | `harris_response` 1,397 | FAST 1,345 + Harris 0,165 = 1,510 | Chậm hơn 0,11 ms |
| NMS | 0,947 | 0,982 | Gần như không đổi |

**DRAM của Stage 1** (ncu, site1 4K, 2 ảnh):

| | Đọc | Ghi | Tổng |
|---|---:|---:|---:|
| V2 | 531,9 MB | 322,5 MB | **854 MB** |
| V4 | 235,5 MB | 108,1 MB | **344 MB** |

Lưu lượng DRAM giảm 2,5×, đúng với dự đoán vì `tmp` không còn đi qua DRAM.

**Phần bỏ memset hoạt động như dự kiến** (0,781 ms của V3 → 0), nhưng phần phát hiện điểm của V4 vẫn **chậm hơn V2 0,11 ms**. Lý do là FAST giờ phải ghi cả bản đồ điểm số: ncu đo 17,7 MB ghi mỗi lần chạy kernel, bằng với V2. Phần tiết kiệm từ Harris không phân kỳ lại rất nhỏ (0,165 ms), vì chỉ 4% warp có góc. Điều này khẳng định lại kết luận của V3: **phân kỳ không phải nút thắt ở bộ dữ liệu này**.

Như vậy, toàn bộ lợi thế của V4 đến từ việc gộp Stage 1. Lợi thế tăng theo độ phân giải (1,08× → 1,32×), vì `tmp` ở 720p (3,7 MB) gần vừa L2, còn ở 4K (33 MB) thì không.

## 6. Hướng tiếp theo

| Nút thắt đo được | Số liệu | Hướng xử lý |
|---|---|---|
| H2D ảnh RGB từ bộ nhớ thường (pageable) | 10,69 ms, chiếm 67% thời gian đầu–cuối của V4 ở 4K (15,94 ms) | Pinned memory + `cudaMemcpyAsync`, 2 stream cho ảnh A và B |
| Phát hiện điểm + NMS | 2,49 ms ở 4K, lớn nhất trong S2 của V4 | Gộp NMS vào cùng kernel với Harris, dùng tile shared, để bản đồ điểm số không phải đi qua DRAM |

## 7. Câu chốt khi bảo vệ

> “V1 chậm vì Top-K chỉ có 8 warp trên 1.280 khe warp của T4, ncu đo 3,1% warp hoạt động. V2 đổi sang 1 block/ô và 1 warp/điểm, đưa số warp hoạt động lên 87–91%. Block 32×4 được chọn vì ghi ảnh xám chỉ cần 1 sector/lệnh thay vì 2. V3 thử bỏ phân kỳ trong Harris. Phân kỳ có thật (2,64/32 lane), nhưng chỉ 4% warp đi vào đoạn đó, và lệnh xóa bản đồ điểm số qua DRAM làm V3 chậm hơn. Từ đó em thấy nút thắt thật là dữ liệu trung gian `float` lớn hơn L2 4 MB. V4 gộp Stage 1 trong shared memory, giảm DRAM của Stage 1 từ 854 xuống 344 MB, nhanh hơn V2 1,08–1,32× và nhanh hơn V0 285× ở 4K.”
