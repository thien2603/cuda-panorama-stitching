# Kết quả phần Thiện · Tiền xử lý, tìm điểm và mô tả điểm

Bản làm việc dựa trên commit `4524de6` của nhánh `ThieuQuangVinh`. Ba bước đầu nhận hai ảnh màu rồi trả về hai tập điểm đặc trưng và descriptor có cùng thứ tự như V0. Từ đó, bước 4 có thể so khớp từng điểm theo chỉ số.

## Cách đọc phép đo

- Máy đo dùng AMD Ryzen 5 6600H, NVIDIA GeForce RTX 3050 Laptop GPU 4 GB, CUDA 12.3, Windows, MSVC 19.38, C++17. Đây là thực nghiệm cục bộ. Đề cuối kỳ yêu cầu đo lại các phiên bản trong cùng phiên Colab GPU.
- Mỗi cấu hình chạy khởi động một lượt, sau đó lấy trung bình 5 lượt. Chương trình đọc ảnh trước khi đo và ghi ảnh sau khi đo. Bảng tổng hợp lấy trung bình cộng của ba cảnh chuẩn, với cùng ba cảnh ở cả ba độ phân giải. Speedup là tỷ số hai thời gian trung bình.
- `front_wall_ms` đo bằng đồng hồ CPU từ đầu pipeline tới khi cả hai tập đặc trưng đã sẵn sàng cho bước 4. Với back V0, số này bao gồm truyền ảnh lên GPU, tính toán, cấp phát, chờ GPU, tải đặc trưng về CPU và giải phóng bộ đệm theo từng lượt. V3 giữ vùng nhớ tạm cho lần sau. Chi phí khởi tạo vùng nhớ trong lượt làm nóng nằm ngoài số đo, nên kết quả thể hiện xử lý lặp.
- `stage1_ms`, `stage2_ms`, `stage3_ms` đo phần xử lý từng bước cho cả hai ảnh. V0 dùng `std::chrono`, V1–V3 dùng CUDA events. `kernel_ms` cộng thời gian các đoạn xử lý trên GPU, `h2d_ms` và `d2h_ms` ghi thời gian truyền hai chiều. `e2e_ms` gồm cả sáu bước. Cột `front_min_ms` và `e2e_min_ms` ở bảng tổng hợp là trung bình của các giá trị nhỏ nhất theo từng cảnh.
- Phép đo chính giữ cố định `--version 0` để bước 4–6 chạy trên CPU. Chỉ đổi `--front 0|1|2|3`. Trong CSV, `front_version` chỉ phiên bản của Thiện, còn `version` và `back_version` chỉ phiên bản của Vinh.

## Tại sao chọn từng phiên bản?

### V0 · Mốc tuần tự

Dùng lại `front_v0` trong `src/v0_orb_stitch.cpp`. Ảnh xám dùng trọng số nguyên 77, 150, 29. Tháp ảnh 6 mức có hệ số 1,2 và Gaussian tách ngang, dọc 7 phần tử. FAST-9 với ngưỡng 14 tạo ứng viên. Harris 5×5 chấm điểm. NMS 3×3 và lưới 8×5 giữ tối đa 4.000 điểm mỗi ảnh. Moment độ sáng trong đĩa bán kính 15 cho hướng. Mỗi điểm có rBRIEF 256 bit.

Ở 1080p, trung bình bước 1 mất 147,52 ms, bước 2 mất 66,58 ms và bước 3 mất 117,53 ms. Cả ba đều có công việc độc lập theo pixel hoặc điểm. Giữ thuật toán V0 cho phép kiểm tra chính xác từng thay đổi trong cách xử lý song song.

### V1 · Chuyển cả ba bước lên GPU

- Bước 1 chia một thread cho mỗi pixel, hai lượt lọc Gaussian và nội suy song tuyến tính giữa hai mức tháp. Các mức phụ thuộc nhau nên xử lý lần lượt.
- Bước 2 chia một thread cho mỗi pixel để tính FAST, Harris và NMS. `atomicAdd` gom điểm theo ô. Mỗi block sắp xếp một ô bằng bitonic sort. Khóa gồm điểm Harris và vị trí, nên thứ tự cuối ổn định dù các thread ghi vào ô theo thứ tự khác nhau. Mỗi mức tháp có một thread trộn 40 danh sách đã sắp xếp. Cách trộn trực tiếp giúp kiểm tra quy tắc chia hạn mức và bù số điểm còn thiếu của V0. Một thread cho mỗi điểm tính hướng.
- Bước 3 chia một thread cho mỗi điểm, xoay mẫu dùng chung từ `get_brief_pattern` và đóng gói 256 phép so sánh vào 8 số nguyên 32 bit. Bước này chỉ mất khoảng 0,24 ms ở 1080p trên V1.

### V2 · Song song hóa việc chọn điểm của bước 2

Ở 1080p, V1 mất 5,94 ms cho bước 2 trên tổng 7,69 ms của ba bước tính toán GPU. Nút thắt là đoạn trộn chỉ có một thread trên mỗi mức, phải liên tục tìm điểm tốt nhất kế tiếp trong 40 ô.

`mergeParallel` thay vòng chọn tuần tự bằng cách để mỗi thread tìm thứ hạng của một ứng viên. Vì từng ô đã sắp xếp, có thể tìm nhị phân xem bao nhiêu điểm trong mỗi ô đứng trước ứng viên. Cộng các số đó cho ra vị trí ghi duy nhất. Lượt đầu ưu tiên hạn mức của từng ô, lượt sau bù phần thiếu. Cuối cùng sắp xếp lại theo mức, điểm giảm dần và tọa độ. Chi phí tăng thêm là nhiều truy cập vào các danh sách khác nhau, đổi lại nhiều ứng viên có thể tính cùng lúc.

Bước 2 ở 1080p giảm từ 5,94 xuống 1,55 ms, nhanh khoảng 3,83 lần. Thời gian giao kết quả cả ba bước giảm từ 18,58 xuống 13,69 ms.

### V3 · Dùng lại vùng nhớ tạm của cả ba bước

Ở 4K, V2 mất 40,36 ms để giao kết quả. Các kernel chiếm 9,93 ms và truyền dữ liệu chiếm 7,62 ms. Phần còn lại khoảng 22,81 ms bao gồm cấp phát, thu hồi, đồng bộ và công việc trên CPU. Đây là cơ sở để thử thay đổi cách quản lý bộ nhớ.

V3 giữ nguyên các kernel của V2. `cachedWorkspace` giữ lại tháp ảnh, điểm Harris, danh sách ứng viên và bộ đệm trung gian trên mỗi GPU theo luồng CPU. `reserve` chỉ cấp lại khi kích thước tăng. Ảnh A và B có vùng kết quả riêng. Chương trình đợi GPU hoàn thành trước khi dùng lại vùng tạm. Cách này giữ VRAM theo kích thước lớn nhất đã xử lý trong tiến trình và phù hợp với cách gọi hai ảnh lần lượt hiện tại.

Ở 4K, thời gian kernel gần như ngang nhau, 9,93 ms ở V2 và 9,92 ms ở V3. Thời gian giao kết quả giảm xuống 18,97 ms. Mức tăng tốc đến từ việc giảm chi phí ngoài kernel.

## Thời gian bước 1–3 cho một cặp ảnh, bao gồm chi phí giao kết quả về CPU

| Mỗi ảnh | V0 (ms) | V1 (ms) | V2 (ms) | V3 (ms) | V1 so với V0 | V2 so với V1 | V3 so với V2 | V3 so với V0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1280×720 | 196,48 | 13,81 | 9,00 | 3,81 | 14,23× | 1,54× | 2,36× | 51,53× |
| 1920×1080 | 333,25 | 18,58 | 13,69 | 6,42 | 17,93× | 1,36× | 2,13× | 51,91× |
| 3840×2160 | 935,58 | 43,78 | 40,36 | 18,97 | 21,37× | 1,08× | 2,13× | 49,31× |

Mỗi hệ số ghi mức tăng tốc của bản mới so với bản cũ, tính bằng thời gian cũ chia thời gian mới.

Xem [bảng tổng hợp](front/summary.csv) và [số liệu theo từng cặp](front/pairs.csv). Khi xét cả sáu bước với back V0, ở 4K thời gian trung bình tăng từ 263,88 ms ở V1 lên 268,67 ms ở V2. Phần sau bước 3 tăng khoảng 8,21 ms, lớn hơn mức tiết kiệm 3,42 ms ở ba bước đầu. Riêng site 1, thời gian bước 6 CPU tăng từ 181,32 lên 198,10 ms. V3 đạt 243,29 ms cho cả sáu bước ở 4K.

## Chạy tích hợp với phần của Vinh

Bảng dưới là **thời gian toàn chương trình** của một lượt đo riêng. Mốc V0 chạy sáu bước trên CPU. Ba cột sau dùng back V1 có sẵn trên nhánh của Vinh cho bước 4–6, lần lượt ghép với front V1, V2 và V3. Back V1 vẫn xử lý một số thao tác trên CPU, gồm sắp thứ tự match, tạo mẫu RANSAC và tinh chỉnh DLT/LM. Sau V1, chỉ phần của Thiện thay đổi.

| Mỗi ảnh | V0 CPU | Front V1 + back V1 | Front V2 + back V1 | Front V3 + back V1 | Nhanh hơn V0 |
|---|---:|---:|---:|---:|---:|
| 1280×720 | 245,69 ms | 19,56 ms | 14,59 ms | 9,79 ms | 25,11× |
| 1920×1080 | 426,03 ms | 30,47 ms | 24,97 ms | 17,80 ms | 23,94× |
| 3840×2160 | 1.242,22 ms | 85,42 ms | 81,96 ms | 65,44 ms | 18,98× |

Trung bình trên ba cảnh chuẩn giảm ở mỗi phiên bản. Từng cặp có thể dao động. Ví dụ, toàn bộ site 1 ở 4K tăng từ 102,35 lên 108,95 ms khi chuyển V1 sang V2, dù riêng ba bước đầu giảm từ 43,26 xuống 32,59 ms. Tốc độ tích hợp bao gồm đóng góp của cả hai thành viên.

Xem [tổng hợp tích hợp](integrated/summary.csv) và [từng phép đo](integrated/pairs.csv).

## Kiểm tra độ đúng

- Mỗi đợt gồm 3 cảnh chuẩn, 1 cặp khó chụp qua kính và 1 cặp tổng hợp có biến đổi đã biết, mỗi cảnh ở 3 độ phân giải. Ba cảnh chuẩn trong repo được tạo từ một ảnh mỗi cảnh. Khi thay bằng các cặp ảnh chụp thật cần chạy lại phép đo.
- Với cả hai cấu hình, trên 15 trường hợp, mỗi bản V1, V2, V3 đều trùng V0 ở 77.635 vị trí đặc trưng tính cả A và B, dữ liệu điểm và 77.635 descriptor 256 bit. Script đối chiếu bản ghi đặc trưng xuất ở lượt khởi động. Ma trận H ghi trong JSON, số match, số inlier, kích thước, trạng thái và SHA-256 tệp JPEG đầu ra cuối cùng đều trùng V0 tương ứng.
- 14/15 trường hợp ghép được. Cặp qua kính 4K chỉ có 7 inlier, homography bị từ chối và chương trình trả ảnh trái với `success=false`. Khớp V0 trên ca này nghĩa là hai bản phát hiện cùng lỗi. Đây là phép kiểm tra tính nhất quán với CPU. Độ chính xác hình học tuyệt đối cần so với ground truth riêng.
- Kiểm thử RANSAC V0 và V1 đều đạt 140/140 inlier trên bộ điểm kiểm thử. Compute Sanitizer memcheck cho front V3 với back V0 trên site 1 ở 720p báo 0 lỗi.

## Chạy lại

Từ thư mục gốc của repo trên máy Windows hiện tại, dùng PowerShell. Bộ biên dịch MSVC cục bộ và tệp thực thi nằm ở thư mục `../.cuda-local` bên ngoài Git.

```powershell
pwsh -NoProfile -File ../.cuda-local/build.ps1
python scripts/benchmark_front.py --exe ../.cuda-local/stitch.exe --runs 5 --output ../.cuda-local/recheck-front
python scripts/benchmark_front.py --exe ../.cuda-local/stitch.exe --runs 5 --integrated --output ../.cuda-local/recheck-integrated
```

Trên Colab có GPU, chạy từ thư mục gốc chứa `src/` và `Group12_Dataset/`. Script dùng thư viện chuẩn Python. Cờ `--fmad=false` giữ thứ tự làm tròn gần với bản CPU.

```bash
mkdir -p build
nvcc -O3 -std=c++17 -arch=native --fmad=false -Xcompiler=-ffp-contract=off -Isrc src/main.cu src/v0_orb_stitch.cpp src/stb_impl.cpp src/front_v1_v3.cu src/back_v1.cu -o build/stitch
python3 scripts/benchmark_front.py --output build/front
python3 scripts/benchmark_front.py --integrated --output build/integrated
```

Ví dụ chạy riêng một cặp với front V3 và back V1.

```bash
pair=Group12_Dataset/dataset/prepared/site1_outdoor/medium
./build/stitch "$pair/left.jpg" "$pair/right.jpg" build/pano.jpg --version 1 --front 3 --runs 5 --save-h build/result.json
```

Mã chính ở [front_v1_v3.cu](../src/front_v1_v3.cu). [Chương trình đo](../scripts/benchmark_front.py) dùng giao diện `--front` tại [main.cu](../src/main.cu). Các sửa đổi tích hợp gồm bỏ đoạn khai báo trùng trong main, bỏ dấu đóng namespace thừa ở V0 và khôi phục tọa độ theo mức tháp khi tải đặc trưng từ GPU. Thuật toán tuần tự dùng làm mốc lấy từ [v0_orb_stitch.cpp](../src/v0_orb_stitch.cpp). Codex hỗ trợ triển khai CUDA, sửa lỗi biên dịch, chạy thử, kiểm chứng và phân tích kết quả.
