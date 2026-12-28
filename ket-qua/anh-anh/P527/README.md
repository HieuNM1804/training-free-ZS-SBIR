# P527 · Đổi thứ tự attention qua 49 patch

Thăm dò sau P526. Khớp thêm khoảng cách đến từ đứng đầu trong 0,25 logit. Chỉ còn 43/132 và 60/160 ca. Chênh vào top 32 +4,922 [−7,180, 16,975] / +13,222 [−5,705, 31,213] điểm phần trăm. Không đủ bằng chứng. Tập neo thay đổi. Xem matched.csv.

Chẩn đoán có nhãn, 40 sketch mỗi lớp, CI bootstrap theo lớp neo 10.000 lượt seed 42, giữ đối chứng cố định. Không dùng lúc truy hồi. Chạy start.py assign525a trong P525, run.py launch và run.py check cho P525 rồi P526, report.py ở từng thư mục.