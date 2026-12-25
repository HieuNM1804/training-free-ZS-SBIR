# P132 · Bất đối xứng sketch và photo khi bỏ tọa độ chọn patch

Bỏ tọa độ logit trên sketch làm hỏng nhiều cặp hơn, trên photo có lợi nhẹ. Trừ đối chứng cùng góc, độ chênh hai phía đạt 2,625 [1,310, 3,998] điểm. Cả hai dự đoán P132 qua kiểm tra đã đặt nhưng hướng quay J có thể tự tạo hiệu ứng trái dấu. P133 kiểm tra cả hai dấu. Không giữ P131 làm phương pháp.

Trên 14.179 sketch, 17.100 photo, 25 lớp Ext‑1. CLIP 30,161, FP 69,159, Qproj 70,186, P01 70,326, Psham 70,353. Mỗi dòng dưới so với FP.

|Bỏ ở|mAP|Δ [CI95]|Sửa / hỏng|Vào / ra top 200|Lấy lại − mất mới + đổi trọng số|
|---|---:|---:|---:|---:|---:|
|Sketch|67,580|−1,579 [−2,417, −0,831]|672739146 / 1268626234|113583 / 148294|2,644 − 5,826 + 1,602|
|Photo|69,512|+0,353 [0,109, 0,605]|480055344 / 362562433|82793 / 75540|2,103 − 1,457 − 0,293|
|Cả hai|68,119|−1,040 [−1,729, −0,379]|974262722 / 1233819287|109726 / 139869|3,284 − 5,386 + 1,063|

Hiệu tương tác +0,187 [−0,272, +0,634]. So với +J cùng góc, riêng sketch giảm 1,769 [0,933, 2,653], riêng photo tăng 0,856 [0,297, 1,443]. Tổn thất mới đóng góp nhiều nhất. Khi ghép cùng số ảnh âm mỗi bên theo hạng FP, hiệu sửa trừ hỏng nhân 100 đổi −3,389 và +1,938. So với FP, mức tăng ghép phía photo có CI đi qua 0. J phản đối xứng nên (Jq)·p = −q·(Jp). Cần kiểm tra ±J. Tái lập từ workspace bằng contrast.py với OPENBLAS_NUM_THREADS=1. Đầu vào P131 giữ nguyên. Seed 42, 10.000 bootstrap lớp ghép. Phân tích thăm dò.
