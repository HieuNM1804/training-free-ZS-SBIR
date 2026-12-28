# P526 · Đổi thứ tự attention qua 49 patch

So cùng một từ trên sketch khác lớp ở hạng sau 512, lệch hạng tối đa theo hệ số 1,05. Trên 110/132 và 132/160 ca ghép được, chênh lệch vào top 32 là +8,565 [4,612, 14,342] / +7,048 [−5,651, 20,338] điểm phần trăm. Bác bỏ theo ngưỡng đã đăng ký. Chênh biên ban đầu còn 1,169 / 0,733 logit. Xem matched.csv.

Chẩn đoán có nhãn, 40 sketch mỗi lớp, CI bootstrap theo lớp neo 10.000 lượt seed 42, giữ đối chứng cố định. Không dùng lúc truy hồi. Chạy start.py assign525a trong P525, run.py launch và run.py check cho P525 rồi P526, report.py ở từng thư mục.