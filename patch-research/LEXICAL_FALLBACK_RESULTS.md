# Tự khớp của sketch phân biệt phần nào độ mạnh nhưng không giúp chọn điểm tốt hơn

[Thiết kế ada48bb5](LEXICAL_FALLBACK_PROTOCOL.md) · [Mã b67a70e3](patchstudy/lexical_fallback.py) · [Ext-1](patchstudy/lexical_fallback_1.json) · [Ext-2](patchstudy/lexical_fallback_2.json)

**Loại cơ chế nội suy dựa trên H.** So FP, mức tăng +9,95 [6,95, 13,04] / +8,22 [2,95, 13,65] điểm mAP. So P376, chênh +2,67 [0,58, 4,60] / −2,41 [−5,53, 1,36]. So trung bình đều, chênh −0,31 [−1,02, +0,20] / −1,25 [−2,08, −0,41]. CI 95% ghép theo lớp 10.000 lần seed 42 trên hai tập phát triển.

| Quy tắc | Ext-1 mAP / P@100 / trắng / hạng đầu | Ext-2 mAP / P@200 / trắng / hạng đầu |
|---|---|---|
| FP | 69,16 / 76,85 / 3,51 / 38,05 | 64,69 / 61,53 / 2,60 / 21,01 |
| K, P376 | 76,44 / 82,22 / 7,03 / 74,09 | 75,32 / 73,29 / 5,29 / 38,08 |
| C, giữ 1.363 từ | 78,02 / 79,99 / 7,82 / 79,70 | 71,24 / 69,93 / 6,23 / 49,49 |
| Trung bình hai điểm | 79,42 / 81,43 / 7,64 / 78,69 | 74,16 / 73,00 / 5,89 / 44,69 |
| Đảo chiều trọng số | 77,65 / 82,01 / 7,83 / 80,14 | 75,17 / 73,74 / 5,90 / 43,24 |
| Thay H bằng 1/N | 78,97 / 81,96 / 6,83 / 72,80 | 74,68 / 73,10 / 5,03 / 38,40 |
| H từ photo | 78,71 / 80,50 / 7,86 / 79,93 | 72,12 / 70,75 / 6,15 / 48,94 |
| Chọn cứng | 78,30 / 80,72 / 7,00 / 73,88 | 72,46 / 70,41 / 5,54 / 44,07 |
| Nội suy theo H của sketch | 79,11 / 80,77 / 7,36 / 76,79 | 72,91 / 71,55 / 5,86 / 45,60 |

C ở đây là U/b, bỏ thừa số hằng theo sketch khi dùng một mình. Trong phép nội suy, thang đo này có ảnh hưởng đến kết quả. So C, precision trung bình tại 100 ảnh đúng đầu tăng 0,78 / 1,54 điểm. So P376 chỉ ở phần sau, tăng 3,49 / 2,39, nhưng 100 ảnh đúng đầu mất 1,98 / 3,37 điểm. Xem [phân rã theo thứ tự hit](RANKING_DEPTH_RESULTS.md). Với C cố định, tăng K một lượng nhỏ có thể làm giảm điểm tổng khi K² + 2HK < HC. Điều kiện này xuất hiện ở 40,97% / 44,33% nhóm 100 ảnh đúng có FP cao và 61,39% / 53,76% phần đúng còn lại. Đây là tính chất của công thức khi hai đầu vào biến thiên độc lập, chưa phải tỷ lệ đảo hạng do điều kiện này.

## Kiểm tra ngưỡng và độ chính xác số

Phân biệt hai nhóm ảnh đúng theo [FP cố định](SAME_POSITIVE_RESULTS.md) bằng K cho AUC trung bình mỗi sketch 76,96% / 74,87%. Ngưỡng K ≥ H cho độ chính xác cân bằng 59,97% / 55,16%, hơn ngưỡng K ≥ 1/N lần lượt 7,95 [5,61, 10,42] và 2,80 [0,14, 5,34] điểm phần trăm. Ngưỡng H chỉ nhận ra 37,77% / 22,85% nhóm FP cao. Mục tiêu lớp của truy hồi khác mục tiêu phân biệt hai nhóm đều đúng. Việc dùng trọng số theo thang này chưa được ủng hộ.

Chạy qua training-free.ipynb trên A100. Lượt 4005dac2 dừng ở kiểm tra tính bất biến AUC khi chia cho H trên Ext-2. Bản b67a70e3 chấm lại hai split và so toàn bộ cặp trong từng truy vấn có AUC khác nhau với độ chính xác gấp đôi. Đúng một truy vấn, một cặp ở Ext-2 có thay đổi quan hệ hòa do sai số tương đối 1,30e−16. AUC của truy vấn đó lệch 8,33e−6 theo thang 0 đến 1, sai số giữa đếm trực tiếp và tìm kiếm nhị phân dưới 6e−17. Thử lặp, đảo và thêm photo, sketch ở mức embedding cho sai số điểm dưới 3e−15. Không mở TU-Berlin.
