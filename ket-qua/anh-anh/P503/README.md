# P503 · Hai hướng đọc có mở thêm cơ hội so với từng hướng?

Hậu kiểm 1.000 / 840 sketch của P351, không dùng làm method. Với mỗi cặp trong 23 hướng DD và ngắt một cập nhật, có 253 trung điểm. Đếm tên thật trong top 32 ở ít nhất một trung điểm, kể cả khi cả 23 hướng đều trượt. Đếm dưới số ca không thể cứu với mọi hệ số không âm của bất kỳ cặp nào bằng số từ luôn xếp trước. Kiểm tra nhóm sau 32, 512 khớp P289. CI 95% theo lớp, 10.000 lần, seed 42.

|Tên sau 512|Ext-1|Ext-2|
|---|---:|---:|
|Tổng|132|160|
|Có một hướng đơn trúng|38|30|
|Có một trung điểm trúng|55|39|
|Trung điểm trúng, mọi hướng đơn trượt|20|11|
|Chắc chắn bị chặn với mọi cặp|52|89|

Dùng nhãn để tìm cơ hội, không thể dùng số trên làm độ chính xác. Có nhiều cặp khác loại hơn cặp cùng loại nên chưa thể quy lợi ích cho khác loại. Xem midpoints.csv. Chạy run.py launch, run.py check và report.py sau P351.