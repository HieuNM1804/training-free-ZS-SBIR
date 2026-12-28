# P415 · Dư địa bên ngoài top 32

Phân tích hậu kiểm có nhãn trên P376. Gọi S là nhóm sketch có tên đúng trong top 32 ở ít nhất một trong bốn cách đọc. Nếu mọi sketch ngoài S không vượt DD, mAP bị chặn bởi DD cộng trung bình của (100−AP_DD) nhân chỉ báo S. Chặn này không áp dụng cho cơ chế có thể tăng điểm ngoài S.

|Nhóm|Ext-1|Ext-2|
|---|---:|---:|
|S|9.852|7.154|
|Thiếu tên|1.074|1.630|
|Có tên, cả bốn cách đều trượt 32|3.253|3.910|
|AP trung bình DD trong nhóm có tên nhưng trượt|31,776|41,593|
|Trần khi chỉ sửa S|83,704|78,494|

Ext-2 cần tăng ít nhất 1,506 điểm toàn tập từ ngoài S, tương đương 3,451 điểm trung bình trên 5.540 sketch, ngay cả nếu toàn bộ S được AP 100. Nếu giữ DD trên nhóm thiếu tên thì 3.910 sketch có tên nhưng trượt phải tăng ít nhất 4,890 điểm trung bình. Không suy ra mọi phương pháp bắt buộc phải tăng ở riêng nhóm đó. Dư địa đến AP 100 của nhóm trượt là 15,652 / 17,990 điểm toàn tập. Không dùng trần làm điểm thuật toán.

Chạy report.py và targets.py sau P376 và P414. Bảng bounds.csv tách mẫu P414 khỏi toàn tập P376. Bảng targets.csv ghi bootstrap ghép cụm lớp, seed 42, 10.000 lượt, CI 95% cho dư địa và lợi ích của bộ chọn dùng nhãn.
