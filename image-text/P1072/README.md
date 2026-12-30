# P1072 · Độ tự tin dự báo cơ hội sửa sau khi ghép độ khó?

Đối chiếu P539 và P540 theo ID, thứ tự, nhãn và AP. Dùng chung 32 đề xuất trên hai nửa gallery. Một sketch được tính là có cơ hội nếu ít nhất một đề xuất cụ thể hơn DD trên 5 điểm AP ở cả hai nửa. Có 351/1.000 ở Ext‑1 và 352/840 ở Ext‑2. Điểm dự báo là âm của xác suất lớn nhất của DD. AUC tính theo cặp sketch cùng lớp, CI95 bootstrap lớp 10.000 lần.

| Ghép theo AP gốc mỗi nửa | Ext‑1 | Ext‑2 |
|---|---:|---:|
| Mọi cặp cùng lớp | 75,12 [68,27, 81,42] | 67,46 [61,44, 73,46] |
| Chênh tối đa 5 điểm | 44,13 [32,48, 58,95] | 47,14 [39,16, 56,91] |

Còn 281 cặp trên 24 lớp và 140 cặp trên 15 lớp. Việc thu hẹp mẫu và điều kiện hóa trên AP chỉ cho phép kết luận chưa có bằng chứng độ tự tin dự báo thêm ngoài độ khó. Chỉ chẩn đoán trên AP đã lưu. Không dùng nhãn hay AP làm bộ chọn. Xem [bảng](summary.csv) và chạy `python audit.py` với hai thư mục P539, P540 cùng cấp.
