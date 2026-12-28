# P481 · Tách thành phần dọc theo tên lớp

Giữ tất cả cặp P480. D là bank đã trừ tâm. Với t là hướng đơn vị của tên đúng trong D, trừ khỏi logit từ u phần (Dᵤ·t) nhân log xác suất tên đã trừ tâm và chia chuẩn hàng tên trong D. Phân nhóm theo DD trước khi chiếu. Nhãn chỉ dùng hậu kiểm.

|Lợi thế hạng 1–32 so với sau 512, điểm phần trăm|Ext-1|Ext-2|
|---|---:|---:|
|Gốc|18,73|15,21|
|Bỏ hướng tên đúng|13,58|10,97|
|Bỏ hướng tên lớp khác|18,26|15,11|
|Mức giảm với tên đúng, CI 95%|5,15 [4,63, 5,74]|4,24 [3,69, 4,85]|

Mức giảm chưa đến một nửa. Khoảng 72% chênh lệch vẫn còn, không suy ra tỷ lệ thông tin hoặc mAP. Hậu kiểm có điều kiện và có dùng nhãn. Bootstrap 10.000 lượt lớp neo, cố định đối tác, seed 42. Từ cache P479, chạy run.py launch rồi check, report.py. [Bảng](projection.csv).
