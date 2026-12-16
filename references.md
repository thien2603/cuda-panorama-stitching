# References — CSC14120 Panorama Stitching (Group 12)

Tài liệu tham khảo xác thực cho toàn bộ thuật toán xử lý ảnh (Stages 1–6) và kỹ thuật song song hóa GPU/CUDA được sử dụng trong đồ án. Mọi hàm/kernel trong `src/v0/*`, `src/v1/*`, `src/v2/*`, `src/v3/*`, `src/v4/*` đều ánh xạ trực tiếp tới mã trích dẫn `[R1]`–`[R19]` dưới đây và **không tùy biến tham số/hằng số theo tập ảnh**.

---

## 1. Xử lý ảnh & Thị giác máy tính (Stages 1–6)

- **[R1] ITU-R BT.601-7 (2011).** *Studio encoding parameters of digital television for standard 4:3 and wide screen 16:9 aspect ratios.* International Telecommunication Union.
  - *Áp dụng (Stage 1 — `rgb_to_gray` / `rgb_to_gray_v1`):* Công thức chuẩn chuyển ảnh màu RGB sang ảnh độ sáng (luma) trực tiếp: $Y = 0.299R + 0.587G + 0.114B$ (không dùng xấp xỉ bit-shift cố định).

- **[R2] P. J. Burt and E. H. Adelson (1983).** *"The Laplacian Pyramid as a Compact Image Code."* IEEE Transactions on Communications, Vol. 31, No. 4, pp. 532–540. DOI: `10.1109/TCOM.1983.1095851`.
  - *Áp dụng (Stage 1 — `build_pyramid`):* Xây dựng tháp ảnh Gaussian đa tỉ lệ (lọc làm mịn trước khi giảm độ phân giải nhằm tránh aliasing).

- **[R3] R. Szeliski (2022).** *Computer Vision: Algorithms and Applications*, 2nd Edition, Springer (bản thảo công khai: https://szeliski.org/Book/).
  - *Áp dụng:*
    - Chương 3.2 (*Linear Filtering*): Tách lọc Gaussian 2D $k\times k$ thành 2 lượt 1D ngang + dọc (*separable convolution*), giảm độ phức tạp từ $O(k^2)$ xuống $O(2k)$ phép toán mỗi pixel; trọng số 1D được tính trực tiếp từ công thức giải tích $G(t) = \frac{1}{Z}\exp\!\left(-\frac{t^2}{2\sigma^2}\right)$ với $\sigma = 1.6$ (theo Lowe `[R9]`) và bán kính $R = 3$ (kích thước $2R+1 = 7 \approx 4\sigma$, không hard-code mảng số thập phân).
    - Chương 3.5 (*Pyramids and Wavelets*): Lấy mẫu giảm độ phân giải song tuyến tính (*bilinear downsampling*) tâm nửa pixel $(x+0.5)r_x - 0.5$.
    - Chương 7.1 (*Points and Patches*) & Chương 8.2 (*Image Stitching*): Đường ống phát hiện đặc trưng, ước lượng homography, biến đổi ảnh ngược (*inverse warping*) và hòa trộn biên (*feather blending*).

- **[R4] E. Rosten and T. Drummond (2006).** *"Machine Learning for High-Speed Corner Detection."* Proceedings of the 9th European Conference on Computer Vision (ECCV 2006), LNCS 3951, pp. 430–443. DOI: `10.1007/11744023_34`.
  - *Link xem trực tiếp & mã nguồn OpenCV sao chép nguyên văn (BSD License):*
    - PDF bài báo gốc (xem Figure 1 — vòng tròn 16 pixel bán kính 3): https://www.edwardrosten.com/work/rosten_2006_machine.pdf
    - Trang chủ FAST của tác giả Edward Rosten: https://www.edwardrosten.com/work/fast.html
    - Bản mở rộng IEEE TPAMI (arXiv): https://arxiv.org/abs/0810.2434
    - **CPU (`src/opencv_fast_cpu.h`) — nguyên văn `makeOffsets` & `cornerScore<16>`:** https://github.com/opencv/opencv/blob/4.x/modules/features2d/src/fast_score.cpp
    - **CUDA (`src/opencv_fast_cuda.cuh`) — nguyên văn `c_table`, `diffType`, `calcMask`, `isKeyPoint` & khối nạp 16 pixel:** https://github.com/opencv/opencv_contrib/blob/4.x/modules/cudafeatures2d/src/cuda/fast.cu
  - *Áp dụng (Stage 2 — `src/v0/stage2_detect.cpp` & `src/v1/stage2_detect.cu`):* Bộ phát hiện góc FAST-9 trên vòng tròn Bresenham bán kính 3 (16 pixel), dùng nguyên văn mã nguồn BSD từ OpenCV cho cả CPU lẫn CUDA (không sửa bất kỳ dòng nào bên trong khối trích dẫn).

- **[R5] C. Harris and M. Stephens (1988).** *"A Combined Corner and Edge Detector."* Proceedings of the 4th Alvey Vision Conference, pp. 147–151. DOI: `10.5244/C.2.23`.
  - *Áp dụng (Stage 2 — `fast9_harris_v1`):* Điểm góc Harris trên cửa sổ $5\times 5$ từ ma trận đạo hàm cấu trúc $M = \sum (\nabla I)(\nabla I)^T$ với phản hồi $R = \det(M) - k \cdot (\operatorname{tr}(M))^2$ ($k = 0.04$).

- **[R6] P. L. Rosin (1999).** *"Measuring Corner Properties."* Computer Vision and Image Understanding (CVIU), Vol. 73, No. 2, pp. 291–307. DOI: `10.1006/cviu.1998.0719`.
  - *Áp dụng (Stage 2 — `ic_orientation_v1`):* Tính hướng đặc trưng bằng tâm khối cường độ (*Intensity Centroid*) trên hình tròn bán kính $r = 15$: $m_{10} = \sum x I(x,y)$, $m_{01} = \sum y I(x,y)$, $\theta = \operatorname{atan2}(m_{01}, m_{10})$.

- **[R7] M. Calonder, V. Lepetit, C. Strecha, and P. Fua (2010).** *"BRIEF: Binary Robust Independent Elementary Features."* Proceedings of the 11th European Conference on Computer Vision (ECCV 2010), LNCS 6314, pp. 778–792. DOI: `10.1007/978-3-642-15561-1_56`.
  - *Áp dụng (Stage 3 — `rbrief_describe_v1`, `get_brief_pattern`):* Bộ mô tả nhị phân 256-bit bằng so sánh cặp cường độ trên ảnh đã làm mịn với phân bố lấy mẫu xấp xỉ Gaussian đẳng hướng quanh tâm patch; khoảng cách so khớp bằng Hamming distance.

- **[R8] E. Rublee, V. Rabaud, K. Konolige, and G. Bradski (2011).** *"ORB: An Efficient Alternative to SIFT or SURF."* Proceedings of the IEEE International Conference on Computer Vision (ICCV 2011), pp. 2564–2571. DOI: `10.1109/ICCV.2011.6126544`.
  - *Áp dụng (Stages 1–3 tổng thể):* Kiến trúc kết hợp tháp ảnh đa tỉ lệ (`scale_factor = 1.2`), phát hiện FAST-9, xếp hạng bằng điểm Harris, tính hướng Intensity Centroid và xoay mẫu BRIEF theo hướng keypoint (*steered/rotated BRIEF* — rBRIEF).

- **[R9] D. G. Lowe (2004).** *"Distinctive Image Features from Scale-Invariant Keypoints."* International Journal of Computer Vision (IJCV), Vol. 60, No. 2, pp. 91–110. DOI: `10.1023/B:VISI.0000029664.99615.94`.
  - *Áp dụng (Stage 4 — `bf_hamming_match_v1`):* Kiểm tra tỉ lệ khoảng cách láng giềng gần nhất và gần nhì (*Lowe's ratio test*: $d_1 < \tau \cdot d_2$) để loại các cặp khớp mơ hồ.

- **[R10] M. A. Fischler and R. C. Bolles (1981).** *"Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography."* Communications of the ACM, Vol. 24, No. 6, pp. 381–395. DOI: `10.1145/358669.358692`.
  - *Áp dụng (Stage 5 — `ransac_eval_v1`):* Ước lượng mô hình bền vững trước nhiễu ngoại lai (outliers) bằng lấy mẫu ngẫu nhiên 4 điểm và đếm tập đồng thuận (inliers).

- **[R11] R. Hartley and A. Zisserman (2004).** *Multiple View Geometry in Computer Vision*, 2nd Edition, Cambridge University Press.
  - *Áp dụng (Stage 5 — Normalized 4-pt DLT & All-inlier DLT + LM refinement):* Chuẩn hóa đẳng hướng tọa độ Hartley trước khi giải phương trình tuyến tính trực tiếp (DLT, Chương 4.4) và tinh chỉnh phi tuyến Levenberg–Marquardt (Chương 4.6).

- **[R12] M. Brown and D. G. Lowe (2007).** *"Automatic Panoramic Image Stitching using Invariant Features."* International Journal of Computer Vision (IJCV), Vol. 74, No. 1, pp. 59–73. DOI: `10.1007/s11263-006-0002-3`.
  - *Áp dụng (Stage 6 — `gain_comp_v1`, `warp_blend_v1`):* Cân bằng phơi sáng vùng chồng lấn (*gain compensation*) và hòa trộn mịn tuyến tính theo khoảng cách biên (*feather blending*).

- **[R13] S. K. Nayar (2025).** *"Image Stitching."* First Principles of Computer Vision (FPCV) Monograph FPCV-2-4, Columbia University (https://fpcv.cs.columbia.edu/).
  - *Áp dụng:* Tài liệu nền tảng do môn học CSC14120 khuyến nghị cho mô hình hóa bài toán ghép ảnh panorama và chuỗi 6 bước pipeline.

---

## 2. Lập trình song song GPU & Tối ưu bộ nhớ CUDA

- **[R14] NVIDIA Corporation (2024).** *CUDA C++ Programming Guide* & *CUDA C++ Best Practices Guide.* https://docs.nvidia.com/cuda/
  - *Áp dụng:*
    - **Phân chia công việc đồng đều giữa các lõi SM (*Thread/Block Decomposition*):** Lưới 2D khối `16×16` (`256` threads/block — bội số của warp size `32`) cho các kernel xử lý pixel (Stage 1, Stage 2 FAST/Harris/NMS, Stage 6 Warp/Blend) và lưới 1D khối `128` threads/block cho các kernel xử lý theo keypoint/hypothesis (Stage 2 Orientation, Stage 3 rBRIEF, Stage 4 Matching, Stage 5 RANSAC).
    - **Truy cập bộ nhớ hợp nhất (*Global Memory Coalescing*) & Bố cục SoA:** Ánh xạ `threadIdx.x` dọc theo trục ngang `x` của ảnh để 32 thread trong một warp truy cập các byte liền kề nhau trên cùng cache line (32B/128B); lưu `DeviceFeatures` dạng *Structure of Arrays (SoA)* (`x[]`, `y[]`, `score[]`, `angle[]`, `level[]`, `desc[]`).
    - **Hiệu quả truyền dữ liệu (*Minimize Host–Device Data Transfers*):** Đẩy ảnh RGB lên GPU một lần duy nhất ở đầu Stage 1, giữ toàn bộ 6 tầng tháp ảnh (`raw`, `smooth`) và buffer trung gian thường trú trên bộ nhớ thiết bị qua Stage 1 → 2 → 3, và bàn giao trực tiếp `DeviceFeatures` trên GPU sang Stage 4 mà không chép ngược về host.
    - **Tái sử dụng bộ nhớ (*Scratch Buffer Reuse*):** Cấp phát 1 lần các buffer dùng chung (`d_blur_tmp`, `d_score_map`) theo kích thước tầng 0 và tái sử dụng cho cả 6 tầng tháp ảnh để tránh chi phí `cudaMalloc`/`cudaFree` lặp lại và kiểm soát dung lượng VRAM (phù hợp GPU 8 GB).
    - **Cơ chế thu gọn song song & nội tại phần cứng:** Dùng `atomicAdd` thu gọn danh sách keypoint sống sót sau NMS (V1 cơ bản) và hàm phần cứng `__popc` cho khoảng cách Hamming (Stage 4).
    - **Đo thời gian chính xác:** Dùng `cudaEventRecord` / `cudaEventElapsedTime` cho mọi kernel và truyền dữ liệu H2D/D2H, tách biệt với warm-up và Disk I/O.

- **[R15] D. B. Kirk and W.-M. W. Hwu (2022).** *Programming Massively Parallel Processors: A Hands-on Approach*, 4th Edition, Morgan Kaufmann (Elsevier).
  - *Áp dụng:* Kỹ thuật **tiling trên bộ nhớ chia sẻ (`__shared__`)** cho bài toán so cặp toàn phần (Chương 5, áp dụng cho **V2 Stage 4** — `bf_hamming_match_tiled_v2`, giảm $128\times$ truy cập global `desc_b`), tối ưu băng thông bộ nhớ, hợp nhất truy cập (*memory coalescing*, Chương 6), bộ nhớ hằng + read-only texture cache `__ldg` (**V2 Stage 6**), và nền tảng reduction song song (Chương 10).

- **[R18] K. E. Batcher (1968).** *"Sorting Networks and Their Applications."* Proceedings of the AFIPS Spring Joint Computer Conference, Vol. 32, pp. 307–314. DOI: `10.1145/1468075.1468121`.
  - *Áp dụng (**V3 Stage 2** — `bitonic_sort_cells_v3`, `canonicalize_level_v3`, kế thừa ý tưởng từ thiết kế `front_v1_v3.cu` của thành viên Trần Danh Thiện):* Mạng sắp xếp song song Bitonic Sort trên từng ô lưới $8\times 5$ và bước chuẩn hóa thứ tự khóa 64-bit `(uint64_t(~__float_as_uint(score)) << 32) | pos` hoàn toàn trên GPU, kết hợp tìm thứ hạng song song bằng tìm kiếm nhị phân (*parallel rank-merge*) trên 40 danh sách đã sắp xếp để loại bỏ hoàn toàn truyền D2H/CPU Top-K/H2D.

- **[R19] M. Harris (2007).** *"Optimizing Parallel Reduction in CUDA."* NVIDIA Developer Technology Technical Presentation (https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf).
  - *Áp dụng (**V2 Stage 6** — `gain_comp_v2` block-level privatization trên `__shared__` giảm xung đột `atomicAdd` toàn cục lên tới $256\times$; và **V3 Stage 5** — `ransac_reduce_best_v3` cây rút gọn song song trên `__shared__` thay thế vòng duyệt đơn luồng của V1).*

---

## 3. Định dạng ảnh I/O thuần C++ (không dùng thư viện ngoài)

- **[R16] Netpbm Project — PPM (Portable Pixmap, Binary P6) Format Specification.** https://netpbm.sourceforge.net/doc/ppm.html
  - *Áp dụng (`src/main.cu` — `load_image_rgb` / `save_image_rgb`):* Đọc/ghi trực tiếp ảnh màu RGB 8-bit không nén định dạng P6 bằng `stdio` thuần C++ (~40 dòng), hoàn toàn không dùng thư viện ảnh ngoài (`stb`/`OpenCV`). Thời gian đọc/ghi đĩa bị loại trừ khỏi thời gian đo hiệu năng.

---

## 4. Sinh mẫu phân bố chuẩn tất định dùng chung CPU ↔ GPU

- **[R17] G. E. P. Box and M. E. Muller (1958).** *"A Note on the Generation of Random Normal Deviates."* The Annals of Mathematical Statistics, Vol. 29, No. 2, pp. 610–611. DOI: `10.1214/aoms/1177706645` — kết hợp bộ sinh chuẩn ISO C++11 **Mersenne Twister (`std::mt19937`)** (M. Matsumoto & T. Nishimura, ACM TOMACS 1998).
  - *Áp dụng (`src/common.h` — `get_brief_pattern`):* Biến đổi hai số đều $u_1, u_2 \in (0, 1]$ từ `std::mt19937(42)` thành mẫu phân bố chuẩn $\mathcal{N}(0, (S/5)^2)$ ($S = 31$, đúng theo bài báo BRIEF `[R7]`) bằng công thức $x = \sigma\sqrt{-2\ln u_1}\cos(2\pi u_2)$, $y = \sigma\sqrt{-2\ln u_1}\sin(2\pi u_2)$. Cách này đảm bảo hoàn toàn tất định giữa `V0` (CPU) và `V1–V4` (GPU) trên mọi nền tảng mà không dùng hằng số seed/bit-shift tùy ý.
