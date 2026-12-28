# P562 · Khi đúng/sai ở hạng đầu giữ nguyên

Hậu kiểm [P558](../P558/README.md) trên chính mẫu P350. Chia theo việc ảnh đầu cùng lớp hay khác lớp trước và sau. Trong từng nhóm cộng AP mới trừ AP DD, rồi chia cho tổng số truy vấn toàn mẫu. Các nhóm không giao nhau. Cùng trạng thái đúng/sai không yêu cầu cùng ID. Nhãn chỉ dùng hậu kiểm.

| Trạng thái ảnh đầu | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| Đúng thành sai |−0,148|−0,574|
| Sai thành đúng |+0,016|+0,390|
| Cả hai đúng |−0,087|−0,259|
| Cả hai sai |−0,093|−0,465|
| Tổng |−0,312|−0,908|

Nhóm giữ nguyên trạng thái gồm 963/1.000 và 781/840 sketch, đóng góp −0,180 [−0,503, 0,112] / −0,724 [−1,726, 0,116]. Đây là phân rã số học theo kết quả, không xác định quan hệ nhân quả. Các CI 95% bootstrap cụm lớp 10.000 lần seed 42 đều chứa 0 cho nhóm này. Dùng nhãn chọn AP tốt hơn giữa DD và P558 trên mỗi truy vấn chỉ đạt 76,750 / 75,515 trên mẫu. Đóng hướng chọn giữa hai đầu ra này. Không suy ra trần cho các hàm điểm khác. Xem [bảng](delta.csv) và [mã](report.py).
