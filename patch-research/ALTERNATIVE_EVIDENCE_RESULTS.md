# Hai thước đo đều lấy nền ngẫu nhiên bằng 1 nhưng lệch mức trên ảnh thật

[Giao thức 5540f1ea](ALTERNATIVE_EVIDENCE_PROTOCOL.md) · [Mã 35f31bd7](patchstudy/alternative_evidence.py) · [Ext-1](patchstudy/alternative_evidence_1.json) · [Ext-2](patchstudy/alternative_evidence_2.json)

**Dừng trộn đều L và V.** Chênh mAP +1,48 [1,01, 2,01] / +1,64 [0,68, 2,80] so FP và −5,80 [−8,01, −3,65] / −8,99 [−12,55, −5,63] so P376. Trong top 200 đã xếp theo điểm này, phía FP có V lớn hơn L ở 95,07% / 93,57% cặp, chiếm trung bình 91,59% / 90,83% tổng điểm. Không dùng trung bình đó để hiệu chuẩn.

| Điểm | Ext-1 mAP / P@100 / trắng / hạng đầu | Ext-2 mAP / P@200 / trắng / hạng đầu |
|---|---|---|
| FP | 69,16 / 76,85 / 3,51 / 38,05 | 64,69 / 61,53 / 2,60 / 21,01 |
| L tương đương P376 | 76,44 / 82,22 / 7,03 / 74,09 | 75,32 / 73,29 / 5,29 / 38,08 |
| V | 69,16 / 76,85 / 3,51 / 38,05 | 64,69 / 61,53 / 2,60 / 21,01 |
| L nhân V | 75,32 / 81,26 / 4,85 / 51,37 | 71,96 / 69,91 / 3,36 / 24,41 |
| Lớn hơn giữa L và V | 69,60 / 77,10 / 3,55 / 38,23 | 65,58 / 62,57 / 2,57 / 20,36 |
| Trung bình, xấp xỉ bậc hai | 70,15 / 77,28 / 3,56 / 38,72 | 65,72 / 62,86 / 2,58 / 20,21 |
| Trung bình, thay FP trong V bằng Q,B | 54,74 / 70,20 / 3,63 / 37,12 | 59,90 / 55,93 / 2,51 / 26,02 |
| Log L cộng FP × 2,8249 | 76,79 / 82,33 / 6,62 / 68,59 | 74,83 / 72,93 / 4,90 / 34,43 |
| Log L cộng FP × 15,8203 | 75,17 / 81,14 / 4,79 / 50,59 | 71,74 / 69,65 / 3,29 / 23,98 |
| Trung bình L và V | 70,64 / 77,58 / 3,62 / 39,23 | 66,34 / 63,55 / 2,59 / 19,95 |

## Hai nhóm xung đột

Trên nhóm A có FP mạnh, P376 trắng, phép trung bình giữ 204/217 và 149/161 lượt vượt ngưỡng. Trên nhóm B ngược lại, giữ 0/51 và 0/91. Phép nhân giữ 95/217 và 67/161 ở A, 9/51 và 17/91 ở B. Phép lấy cực đại cũng mất toàn bộ nhóm B. Tăng so cực đại +1,04 [0,77, 1,34] / +0,75 [0,39, 1,16] chưa khắc phục việc không giữ được nhóm này. Xem [định nghĩa](CONFLICT_BOUNDS_RESULTS.md). Cận tuyến tính trước đó không áp dụng trực tiếp cho phép trộn mới.

## Kiểm chứng

Chạy qua training-free.ipynb trên A100, dùng cache trực tiếp xác minh SHA. Chuỗi 112 số hạng so với tích phân Gauss–Jacobi 160 điểm trên 1.001 cosine từ −1 đến 1 cho sai số log V dưới 3e−14. Kiểm tra thay đổi batch ảnh và truy vấn ở mức embedding cho sai số dưới 2e−14. V tăng nghiêm ngặt theo cosine ở số thực. Tái chuẩn hóa FP ở float64 khiến 1.484 / 1.173 vị trí trong top 200 khác so với FP float32, không đổi vị trí đầu ở bất cứ truy vấn nào. mAP thay đổi dưới 0,001. Khoảng ghép lớp 95% với 10.000 lần seed 42, chưa điều chỉnh nhiều kiểm định. Không mở TU-Berlin.
