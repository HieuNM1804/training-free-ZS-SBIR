# Đổi mã vị trí gây phần lớn mức giảm khi đệm ảnh ở một góc

[Giao thức d41160bb](CANVAS_PROTOCOL.md) · [Mã hóa 022522d1](patchstudy/canvas_encode.py) · [Chấm dbca670a](patchstudy/canvas_grade.py) · [Đặc trưng 1](patchstudy/canvas_encode_1.json) · [Đặc trưng 2](patchstudy/canvas_encode_2.json) · [Điểm 1](patchstudy/canvas_grade_1.json) · [Điểm 2](patchstudy/canvas_grade_2.json)

**Khi thêm lề trọn một patch ở bên phải và dưới cùng, giữ nguyên 49 mã nội dung ban đầu, thay đổi vị trí của các mã này làm giảm 8,98 [6,34, 11,87] và 6,85 [4,79, 8,96] điểm.** Thêm 15 token trắng có tác động −0,46 [−0,91, −0,002] / −0,18 [−0,87, 0,55]. Hai đóng góp tính trung bình hai thứ tự can thiệp. Tương tác chênh lệch kép là −0,24 / −0,14 và hai khoảng đều chứa 0. Tỷ lệ trắng tăng do vị trí +4,94 [3,14, 7,05] / +3,08 [2,00, 4,14] điểm phần trăm.

| Trạng thái sketch so cùng B photo | Ext-1 mAP@all | Trắng 200 (%) | Ext-2 mAP@200 | Trắng 200 (%) |
|---|---:|---:|---:|---:|
| A. Gốc 49 ô | 76,44 | 7,03 | 75,32 | 5,29 |
| B. Chỉ đổi vị trí 49 ô | 67,58 | 12,05 | 68,55 | 8,37 |
| C. Thêm 15 ô, giữ vị trí gốc của 49 ô | 76,10 | 7,63 | 75,21 | 5,42 |
| D. Thêm 15 ô và đổi vị trí 49 ô | 67,00 | 12,50 | 68,30 | 8,50 |
| 49 ô dùng vị trí trung bình bốn góc | 74,00 | 8,34 | 72,50 | 6,21 |
| Trung bình AP của bốn góc | 66,81 | 12,77 | 68,00 | 8,68 |
| Ảnh đặt giữa với lề 16 pixel | 66,29 | 13,27 | 66,96 | 9,37 |

Tác động của phép đổi vị trí bao gồm dịch tọa độ, thay đổi độ trải và biến dạng chiều dài, hướng của mã do nội suy. Chưa thể gán nguyên nhân cho một yếu tố riêng. Đệm giữa lề 16 điểm ảnh còn thấp hơn kỳ vọng ở bốn góc −0,52 / −1,04. Đối chứng này đổi cả phân mảnh nét, không tách được riêng hiệu ứng đó. Chưa chứng minh thay đổi mã vị trí ở độ phân giải gốc giúp nhận diện. [Đối chứng trước đây](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a212d0a7/docs/POSITIONAL_PRIOR_RESULTS.md) cũng đã bác bỏ cách thay mọi vị trí bằng một vector hằng.

Nhánh research/direct-canvas, A100-SXM4-40GB qua training-free.ipynb. Sau [stroke_cuts.py](STROKE_CUTS_RESULTS.md) chạy canvas_encode.py với 10 worker đọc ảnh, lô 80, rồi canvas_grade.py với lô 384 truy vấn độc lập. Mã nội dung 49 ô trùng ở mẫu đối chiếu cả hai split, sai khác đầu ra so ảnh đệm trực tiếp dưới 8 × 10⁻⁷. A khớp đặc trưng Q gốc trên toàn bộ tập trong 1,6 × 10⁻⁶. Khoảng 95% ghép theo lớp 10.000 lượt seed 42, chưa hiệu chỉnh nhiều thử nghiệm. Không dùng TU-Berlin.
