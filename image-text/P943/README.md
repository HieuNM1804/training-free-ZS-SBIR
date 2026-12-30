# P943–944 · Tách dự đoán cấu trúc khỏi khả năng phân biệt

Dùng conv1 không chồng lấn, xác định độ dịch từ vị trí chẵn, chấm ma trận Gram đã trừ trung bình trên vị trí lẻ. Chín độ dịch bảo toàn chẵn lẻ. Không sửa đầu vào. Phân tích sau chấm trên các bộ ba P931 theo P376, có 1.000/1.000 và 476/840 sketch. Bootstrap ghép lớp 10.000 seed 42.

|Thống kê|Ext‑1|Ext‑2|
|---|---:|---:|
|Tỷ lệ chọn đúng|51,20%|48,74%|
|Ảnh đúng, tăng tương quan so với không dịch|0,0541|0,0516|
|Chênh mức tăng giữa đúng và sai|0,0057 [−0,0072, 0,0188]|−0,0057 [−0,0232, 0,0120]|

Loại. Cả hai chênh lệch với đối chứng tráo và thay sketch khác lớp cũng chưa chắc dương. Nhãn chỉ dùng để chẩn đoán. Không suy ra điểm toàn tập hay kết luận mọi cách khớp vùng đều thất bại. [Kế hoạch](plan.md) · [Bổ sung](plan944.md) · [P943](effects943.csv) · [P944](effects944.csv).
