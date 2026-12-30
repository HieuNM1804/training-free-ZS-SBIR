# P977 · Đối thủ có dự báo được lỗi ở nửa gallery khác?

Trên 1.000 / 840 sketch, mỗi từ được chấm riêng bằng AP theo lớp trên nửa A. Tính xác suất trung bình của những từ đạt AP từ 50 cho mỗi lớp. Chọn lớp sai cao nhất rồi đo phần mất AP quy cho lớp đó ở nửa B, đổi vai hai nửa. Nhãn và phân bố gallery chỉ dùng sau khi chốt điểm. Với H hit, mỗi ảnh sai trước hit ở hạng r nhận 1/(rH). H bằng 0 được tách riêng. Không phải mAP. Hai nửa không có vector photo trùng byte xuyên nửa. Điều này không bảo đảm mọi cặp ảnh gần trùng đều cùng nửa.

|Chẩn đoán P376|Ext‑1|Ext‑2|
|---|---:|---:|
|Tỷ trọng phần mất có thể quy cho ảnh sai|34,45%|56,58%|
|Một từ mạnh nhất|28,89%|48,37%|
|Chênh ghép lớp, điểm phần trăm|5,56 [4,06, 7,11]|8,21 [5,56, 11,22]|
|Tỷ lệ theo số photo lớp|4,25%|5,26%|
|Lượt không hit|0%|3,39%|

DD tăng 4,16 / 8,43 điểm phần trăm so với một từ. P376 qua ngưỡng trên mẫu, DD không qua ở Ext‑1. Chưa xác định tín hiệu riêng của sketch. Đối chứng chưa kiểm soát danh tính lớp và việc phân bố xác suất cũng trực tiếp tạo điểm gốc. T4 76,30 / 31,15 giây. Bootstrap ghép lớp 10.000 lần seed 42. Chạy p977 sau P974c rồi report977.py. [Kế hoạch](plan.md) · [Bảng](effects977.csv).
