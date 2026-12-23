# Độ ổn định của tên khi đổi mẫu câu

22/12/2026 · `research/role-cycle-reliability`, nền `4922e206` · [Kế hoạch và cơ chế](role_cycleword-plan.md) · [B1 và W₀](../../../experiments/ext1_pair_replay/role_bcycleword.py) · [Z](../../../experiments/ext1_pair_replay/role_ncycleword.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_cycleword_report.py) · [Số liệu](role_cycleword.txt).

Loại can thiệp. T4 0 chấm B1 và W₀ riêng trên 601 tên, T4 1 chấm Z trên 32.875 từ. 14.179 sketch và 17.100 photo chưa lọc trùng, chỉ Ext‑1 phát triển. Ảnh được xử lý độc lập. Dùng xác suất hai chiều CLS văn bản nhận ra chính từ đó qua mẫu câu khác làm độ tin cậy từ, rồi chuẩn hóa lại phân bố từng ảnh. Không ghép từ điển. B1 giữ giải mã gốc. W₀ và Z dùng tích vô hướng gốc. Bootstrap ghép 25 lớp seed 42 với 5.000 lượt, hoán vị cố định seed 42. Sai số tái lập AP tối đa 0 với B1 và Z, 4,67e−5 trở xuống với W₀.

| Hệ | Gốc | Có trọng số | Hoán vị | Δ mAP@all [CI95] | Trần chọn giữa gốc và có trọng số theo từng sketch |
|---|---:|---:|---:|---:|---:|
|B1|68,803|68,739|68,671|−0,063 [−0,188, 0,041]|+0,088|
|W₀|74,587|74,515|74,454|−0,072 [−0,203, 0,029]|+0,066|
|Z|75,101|74,901|68,724|−0,200 [−1,938, 1,409]|+1,725|

Trong 601 tên, 75,37% có trọng số >0,99. Tổng biến phân trung bình của phân bố B1 bằng 0,0114. Trong Z, tỷ lệ bão hòa chỉ 4,54%. Tổng biến phân 0,5071 cho sketch và 0,5020 cho photo. Z hơn hoán vị 6,177 điểm nhưng thua gốc. Khoảng tin cậy chỉ phản ánh lấy mẫu lớp cho một hoán vị, không ước lượng biến thiên giữa các hoán vị.

Sau chấm, dùng nhãn và AP toàn gallery để đo trần chọn nhị phân ở Z. Chung một quyết định cho mỗi lớp đạt tối đa +1,486 điểm, theo tên đầu +1,182, theo cặp lớp và tên đầu +1,608. Chọn theo lợi ích của sketch khác nguồn có cùng tên đầu đạt +0,841. Đây chỉ là phép chẩn đoán cho đúng hai bảng xếp hạng đã tạo. Không suy rộng cho mọi cách dùng ngôn ngữ. Không triển khai thành bộ chọn.
