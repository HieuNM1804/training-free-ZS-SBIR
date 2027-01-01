# Dùng màu từ chính photo để tô sketch làm giảm khả năng truy hồi

[Giao thức ba26366c](COLOR_COMPLETION_PROTOCOL.md) · [Mã hóa e05bb5ea](patchstudy/color_completion_encode.py) · [Chấm e936d68b](patchstudy/color_completion.py) · Mã hóa [1](patchstudy/color_completion_encode_1.json), [2](patchstudy/color_completion_encode_2.json) · Xếp hạng [1](patchstudy/color_completion_1.json), [2](patchstudy/color_completion_2.json)

**Loại cách ghép màu này.** Với sáu bản tô giống hệt nhau, lấy trọng số màu từ photo làm mAP giảm 1,92 [1,04, 2,86] / 2,89 [1,76, 3,98] điểm so với trộn đều. Khi ghép đúng màu, cả ảnh đúng lẫn ảnh sai gần hòa đều có xu hướng tăng log điểm trung bình. Chưa có bằng chứng tăng khả năng phân biệt hai phía.

| Điều kiện | Ext-1 mAP@all / P@100 / trắng / hạng đầu | Ext-2 mAP@200 / P@200 / trắng / hạng đầu |
|---|---|---|
| FP |69,16 / 76,85 / 3,51 / 38,05|64,69 / 61,53 / 2,60 / 21,01|
| P376 |76,44 / 82,22 / 7,03 / 74,09|75,32 / 73,29 / 5,29 / 38,08|
| Ghép đúng màu photo |71,19 / 77,66 / 5,97 / 48,92|68,25 / 65,75 / 8,68 / 57,51|
| Trộn đều |73,11 / 79,14 / 5,84 / 49,78|71,14 / 69,04 / 6,81 / 45,95|
| Ghép màu bù |72,34 / 79,18 / 5,26 / 41,44|71,33 / 69,34 / 4,95 / 34,84|
| Hoán vị vòng kênh |71,74 / 78,47 / 4,99 / 40,44|71,09 / 68,94 / 4,40 / 31,20|
| Chỉ tô xám |74,58 / 80,97 / 6,16 / 59,63|76,52 / 74,44 / 5,45 / 38,90|

Trắng là phần trăm sketch có 0 ảnh đúng trong 200 kết quả. Hạng đầu báo trung bình, trung vị là 1. Lần lượt các màu R, G, B, C, M, Y cố định cho 68,54 / 70,05 / 71,07 / 70,20 / 69,02 / 70,43 trên Ext-1 và 68,18 / 68,85 / 71,44 / 67,59 / 69,98 / 65,83 trên Ext-2. Mức bao quanh trung bình theo pixel của sketch trung vị là 6,48% / 5,61%. Tô xám dùng Q của P376, khác [lượt cũ dùng FP](ENCLOSURE_RESULTS.md).

| Ghép đúng màu trừ đối chứng | Ext-1 và CI 95% | Ext-2 và CI 95% |
|---|---:|---:|
| FP | +2,03 [−1,70, 5,51] | +3,56 [−6,23, 12,87] |
| P376 | −5,25 [−8,40, −2,12] | −7,07 [−14,04, −0,12] |
| Màu bù | −1,15 [−2,85, 0,64] | −3,08 [−4,74, −1,36] |
| Hoán vị vòng | −0,55 [−2,38, 1,40] | −2,84 [−4,63, −0,95] |
| Xám | −3,39 [−6,16, −0,79] | −8,26 [−14,69, −2,26] |

Trong nhóm FP mạnh nhưng P376 trắng, ghép đúng màu khôi phục mức mạnh ở 101/217 và 34/161 sketch. Hoán vị vòng kênh đạt 102 và 47. Tô xám đạt 92 và 62. Ở chiều ngược lại ghép đúng giữ 32/51 và 71/91, so với hoán vị 35 và 75. Chỉ đếm sau xếp hạng.

## Biên gần hòa

Trên 76.318 / 61.433 cặp đúng–sai cách nhau ≤0,01 log điểm trong 8 biên đầu theo P376, lấy log tỷ số ghép màu so với trộn đều cho mỗi ảnh. Xét từng photo với độ lệch màu TV so với đều thấp (≤5/12) hoặc cao. Hiệu giữa hai mức của ảnh đúng trừ hiệu của ảnh sai là −0,017 [−0,075, 0,042] / −0,0001 [−0,068, 0,074].

| Loại photo | Ext-1 thấp → cao | Ext-2 thấp → cao |
|---|---|---|
| Đúng | +0,029 → +0,061 (21.336 / 54.982) | +0,050 → +0,109 (13.746 / 47.687) |
| Sai | +0,032 → +0,081 (26.671 / 49.647) | +0,037 → +0,096 (16.221 / 45.212) |

Cân bằng hai thứ tự đúng/sai, chọn ảnh tăng nhiều hơn cho độ chính xác 48,65 [43,51, 54,02] / 51,69 [46,42, 57,88]%. TV là độ lệch của phân bố sáu màu, không đo độ bão hòa tuyệt đối. Màu nền, sắc độ và cách tô cả lỗ trên vật thể có thể ảnh hưởng.

## Hậu kiểm gợi ý thí nghiệm tiếp

Tô xám so với P376 tăng ở 11/25 và 11/21 lớp. Bốn lớp P376 dưới 50 từng được ghi nhận ở [P1123](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P1123/README.md) đều tăng trên chỉ số chính, ray +17,93, saw +10,26, raccoon +7,27, bat +13,47. Tất cả bốn lớp chung giảm trên cả hai split. Chọn lớp theo AP thấp sẵn có thể tạo hiệu ứng hồi quy về trung bình. Không dùng danh tính lớp trong thuật toán.

## Kiểm tra và tái lập

A100 qua training-free.ipynb. Từ [đặc trưng P376](DIRECT_GAP_RESULTS.md) và pixel RGB đã kiểm tra, đặt PYTHONPATH tới ab_src, chạy `python -Bu ../patchstudy/color_completion_encode.py > color_completion_encode.log` rồi `python -Bu ../patchstudy/color_completion.py > color_completion.log`. OpenCV 4.14.0, scikit-image 0.25.2, 10 worker đọc ảnh. 54 kiểm tra liên thông, sai số tái lập Q gốc dưới 1,55e−6. Chấm riêng từng cặp trên 8 cặp mỗi split, sau đó đọc lại ảnh, tạo lại vùng, đặc trưng và hệ số. Thêm cả photo mạnh hơn ở 16/16 trường hợp, đảo, bớt, nhân đôi gallery và thay các sketch khác. Độ lệch điểm lớn nhất 2,02e−7 / 5,67e−7, ngưỡng 2e−4. Điểm cao được dùng riêng cho phép thử này.

Toàn bộ ảnh, không loại bản trùng. [KD-SBIR](ab_src/tf_sbir/metrics.py) 10 worker trên [thứ hạng đơn điệu](patchstudy/ranking_depth.py) của ghép màu ở hai độ sâu khớp công thức theo hạng trong 0,000020 điểm phần trăm mỗi truy vấn. Đối chứng tính theo hạng. Seed 42 để phá hòa và bootstrap lớp 10.000 lượt. Hai split đã dùng phát triển. Không hiệu chỉnh nhiều lần thử, không mở TU-Berlin.
