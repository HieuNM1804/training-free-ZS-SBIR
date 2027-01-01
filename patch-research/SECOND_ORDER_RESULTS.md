# Thay thành phần bậc hai kém phép cộng trực tiếp

[Giao thức e477cfa3](SECOND_ORDER_PROTOCOL.md) · [Mã 4745e000](patchstudy/second_order.py) · [Ext-1](patchstudy/second_order_1.json) · [Ext-2](patchstudy/second_order_2.json)

**Loại giả thuyết thay thành phần bậc hai.** Mức tăng so với FP là +7,21 [4,75, 9,76] / +9,54 [5,87, 13,39], song chênh so P376 là −0,07 [−1,02, 0,82] / −1,09 [−2,08, −0,13]. So với cộng FP trực tiếp cùng hệ số, chênh −0,42 [−1,25, 0,41] / −0,60 [−1,55, 0,33]. Không đủ bằng chứng cho đóng góp riêng của phép trừ bậc hai.

| Quy tắc | Ext-1 mAP@all | Trắng 200 (%) | Ext-2 mAP@200 | Trắng 200 (%) |
|---|---:|---:|---:|---:|
| FP | 69,16 | 3,51 | 64,69 | 2,60 |
| P376 | 76,44 | 7,03 | 75,32 | 5,29 |
| Bỏ bậc hai | 74,74 | 6,57 | 74,04 | 4,06 |
| Thay bằng đẳng hướng, vẫn Q B | 75,01 | 6,71 | 74,52 | 4,22 |
| Đổi bộ đọc sang FP, giữ C | 75,18 | 5,73 | 73,48 | 3,49 |
| Trừ C xoay và thêm đẳng hướng FP | 76,66 | 6,62 | 75,31 | 4,58 |
| Cộng đẳng hướng FP | 76,79 | 6,62 | 74,83 | 4,90 |
| Thay bậc hai bằng đẳng hướng FP | 76,37 | 6,42 | 74,23 | 4,05 |

So với P376, giảm tỷ lệ trắng 0,61 [0,02, 1,18] / 1,24 [0,47, 2,15] điểm phần trăm. Hạng đúng đầu tiên trung bình tốt hơn 6,82 / 9,15 vị trí, nhưng trung bình số ảnh đúng trong 200 kết quả đầu giảm 1,18 / 1,56. Một vài ảnh đúng được đưa lên không đồng nghĩa cả danh sách tốt hơn. Hệ số 2,8249133 tính trực tiếp từ từ điển cố định, không dùng thống kê gallery.

Nhánh research/direct-second-order, [dữ liệu và kiểm tra](DIRECT_GAP_RESULTS.md). Chạy second_order.py trên A100-SXM4-40GB qua training-free.ipynb. Float64 cho tính điểm, công thức logsumexp kiểm tra trên 9 × 9 cặp mỗi split, sai số dưới 3,3 × 10⁻¹⁴. Thử từng cặp, thêm, đảo và lặp ứng viên cùng sketch khác trên 16 cặp đặc trưng mỗi split cho sai số dưới 2,8 × 10⁻¹⁴. Đây là kiểm tra tại mức vector. mAP, precision, tỷ lệ trắng, hạng ảnh đúng đầu tiên và số ảnh đúng có trong delta, hướng phép thử trừ đối chứng. Khoảng ghép theo lớp 95%, 10.000 lượt seed 42, chưa hiệu chỉnh thử nhiều lần. Không chấm TU-Berlin.
