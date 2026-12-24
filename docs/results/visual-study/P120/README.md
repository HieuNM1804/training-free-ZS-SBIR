# P120 · Hướng thay đổi do đúng vị trí chưa cải thiện toàn bảng

**Bác giả thuyết.** Ở cùng góc, giữ đúng vị trí làm giảm hỏng trong các cặp ghép ở đầu bảng. Cả bốn đối chiếu đều không tăng hiệu ghép toàn bảng một cách đáng tin cậy. Chưa thể quy cho riêng photo. Cần tìm phép tính ảnh hưởng đồng thời tới nhiều ảnh đúng ở xa.

R là P01, S là Psham, I tráo ngược. Trong SR, chữ đầu chỉ hướng ở không gian tiếp diện FP, chữ sau chỉ góc. Q chỉ can thiệp sketch. X là đổi chéo dùng riêng cho chẩn đoán. [Kế hoạch](plan.md) · Tiền lệ (tệp cục bộ).

|Chênh|ΔmAP [CI95]|Giảm hỏng đầu bảng|Hiệu ghép toàn bảng|Cặp sửa / hỏng|Đúng vào / ra 200|
|---|---:|---:|---:|---:|---:|
|P01-SR|-0.087 [-0.592, +0.372]|+0.039 [+0.006, +0.071]|-0.272 [-1.278, +0.644]|635256977 / 812092935|189840 / 184550|
|RS-Psham|-0.070 [-0.654, +0.460]|+0.042 [+0.004, +0.076]|-0.302 [-1.408, +0.718]|734499051 / 933625507|229198 / 223179|
|P01-IR|-0.079 [-0.564, +0.359]|+0.039 [+0.006, +0.070]|-0.242 [-1.201, +0.653]|630742026 / 798686512|188056 / 183002|
|RI-I|-0.065 [-0.624, +0.443]|+0.041 [+0.004, +0.076]|-0.266 [-1.324, +0.724]|728975104 / 916278108|225819 / 220467|
|QR-QSR|+0.139 [-0.303, +0.647]|+0.028 [-0.025, +0.091]|-0.162 [-0.763, +0.492]|404530838 / 492954004|103584 / 95821|
|QRS-QS|+0.220 [-0.299, +0.827]|+0.027 [-0.027, +0.090]|-0.172 [-0.795, +0.509]|442869485 / 525957555|115800 / 105112|

Tách ΔAP theo hạng ban đầu của từng ảnh đúng. Các số cộng lại đúng ΔAP, sai số kiểm tra dưới 0,0001 điểm. Hai cột ghép trên dùng trọng số 100/(Rr) và không bằng ΔAP. Các khoảng là bootstrap 10.000 lần theo 25 lớp với seed 42.

|Chênh|1–200|201–1.000|Sau 1.000|
|---|---:|---:|---:|
|P01-SR|+0.031 [-0.041, +0.094]|+0.015 [-0.262, +0.268]|-0.133 [-0.303, +0.025]|
|RS-Psham|+0.036 [-0.051, +0.111]|+0.042 [-0.279, +0.336]|-0.148 [-0.344, +0.036]|
|P01-IR|+0.029 [-0.043, +0.093]|+0.018 [-0.247, +0.256]|-0.126 [-0.289, +0.027]|
|RI-I|+0.033 [-0.054, +0.108]|+0.043 [-0.261, +0.319]|-0.141 [-0.328, +0.035]|
|QR-QSR|+0.066 [-0.030, +0.177]|+0.120 [-0.168, +0.457]|-0.048 [-0.116, +0.029]|
|QRS-QS|+0.093 [-0.024, +0.231]|+0.177 [-0.164, +0.582]|-0.050 [-0.124, +0.034]|

Trong top 200 FP chỉ 813.554/2.152.922 lượt ảnh đúng có đối thủ ở cả hai phía, trên 8.428 sketch. So P01 với SR, chỉ số hỏng giảm 0,0394 nhưng tổng khối lượng sửa và hỏng cũng giảm 0,0350. Sau khi đồng nhất khối lượng này mỗi truy vấn, chênh hiệu ghép +0,040 [−0,026, +0,098]. Hiệu ghép là tổng có trọng số của các cặp sửa trừ các cặp hỏng. Kết quả thăm dò không chứng minh cơ chế giảm hỏng nhờ đúng vị trí. Cần chuyển khỏi việc chỉnh đường vào MLP 11. Độ phủ (tệp cục bộ) · Cân khối lượng (tệp cục bộ).

## Bằng chứng

Kaggle offline, hai T4, 14.179 sketch đơn, 17.100 photo RGB. Hai phần chạy 1.532 và 1.529 giây, độ trễ trung vị 24,1 và 24,2 ms cho 16 cách đọc chung. Sáu đối chứng khớp P119. Cờ sai khác khi đổi gallery được giữ nguyên. [Điểm](metrics.csv) · [Lớp](classes.csv) · [Đối chiếu](paired.json) · Ví dụ (tệp cục bộ) · [Bằng chứng](validation.json) · So khớp 142 phần (tệp cục bộ) · [Quyết định](decision.json).

Thư mục `experiments/visual_angle_exchange` của `research/visual-angle-exchange`. Từ gốc dự án, chạy `check.py` trên ví dụ mô phỏng. Trên phiên Kaggle offline sạch của dự án dùng `launch.py --start`, `pull.py --watch`, `finish.py`. Chạy lại hậu kiểm từ dữ liệu đã lưu bằng `verify_repeat.py`, `volume.py`, `coverage_analysis.py` và `store_report.py`. Gói `visual.tgz` SHA‑256 `423787c734fe05bcf6453ff91f9b8ed2e90801afbc97e4ec0be5fcf548bd646f`.
