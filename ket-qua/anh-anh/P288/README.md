# P288 · Đưa tên đúng vào top 5 bằng nhãn

Chỉ dùng nhãn sau khi trích xuất để chẩn đoán. Toàn bộ 14.179 và 12.694 sketch, 17.100 và 12.552 photo. P249 DD, beta 90, dot. Sai nghĩa là top 1 khác tên lớp chính xác, kể cả từ đồng nghĩa. Giữ nguyên khi top 1 đúng. Đổi xác suất từ đúng với vị trí rút đều 1–5 riêng cho từng ảnh. Photo dùng chung cho mọi truy vấn trong mỗi lượt. Seed 42–46.

fixed giữ nguyên 5 lớp thiếu từ. all thêm cột chung theo nhãn khởi tạo bằng 0 cho teddy_bear, wine_bottle, rhinoceros, skyscraper và songbird. miss chỉ sửa nếu từ đúng ngoài top 5, seed 42–44. sketch và photo dùng từ điển gốc. CI ghép cặp 10.000 lần theo lớp. Xem raw.csv và scores.csv.

| Phép thử | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| DD | 76.2512 | 74.5267 |
| sketch | 88.4424 | 91.0404 |
| photo | 79.1136 | 74.8453 |
| fixed | 93.7859 | 92.7694 |
| all | 94.3100 | 95.2924 |
| fixed_miss | 93.8912 | 92.7297 |
| all_miss | 94.4156 | 95.2209 |

Can thiệp trên sketch cho mức tăng lớn hơn. Chưa xác định nguyên nhân thuộc encoder nào. Không tính vào mục tiêu 80.
