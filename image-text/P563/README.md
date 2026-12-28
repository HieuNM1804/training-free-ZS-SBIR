# P563 · Độ hiếm của từ khớp mạnh nhất

Trên các cặp ghép của [P560](../P560/README.md), đặt M = maxᵢ qᵢpᵢ. Giữ hai dãy xác suất, tính xác suất cực đại sau hoán vị đều tên từ nhỏ hơn M. Sắp q giảm dần. Ở hàng i tính từ 0, có bᵢ cột mà qᵢpⱼ ≥ M. Các tập cấm lồng nhau, nên xác suất cần tìm là tích max(0, 1 − bᵢ/(N−i)). Dùng log để so hạng. Kiểm chứng công thức bằng liệt kê các hoán vị với N từ 2 đến 7, kể cả hòa.

|Tỷ lệ ảnh đúng thắng ảnh sai ghép gần điểm DD| Ext-1 | Ext-2 |
|---|---:|---:|
|Cực đại gốc|56,60%|52,98%|
|Độ hiếm theo hoán vị|49,52%|50,78%|
|Chênh điểm % và CI 95%|−7,08 [−14,80, 0,36]|−2,20 [−8,95, 3,42]|

Mỗi truy vấn có trọng số như nhau, hòa tính nửa. Chỉ có 203/1.000 và 402/840 sketch ghép được. Bootstrap 10.000 lượt ghép theo lớp, seed 42. Không vượt tiêu chí so với ngẫu nhiên và cực đại gốc. Dừng ở chẩn đoán. Hoán vị giả định các từ có thể đổi chỗ cho nhau, điều này không mô tả mọi quan hệ ngữ nghĩa. Đây là tỷ lệ thắng cặp, không phải mAP. Xem [bảng](conditional.csv) và [mã](report.py).
