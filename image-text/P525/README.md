# P525 · Đổi thứ tự attention qua 49 patch

Tên sau 512, hoán vị trọng số tối đa hóa biên tuyến tính giữa tên thật và từ đang thắng, rồi tính lại MLP và LN, đưa 89/132 và 105/160 tên vào top 32. Cùng thao tác cho từ liền hạng đưa 29/132 và 33/160 vào. Biết tên trước. Từ liền hạng chưa kiểm soát được đặc tính riêng của từ. Cần đọc P526 và P527. Xem effects.csv.

Chẩn đoán có nhãn, 40 sketch mỗi lớp, CI bootstrap theo lớp neo 10.000 lượt seed 42, giữ đối chứng cố định. Không dùng lúc truy hồi. Chạy start.py assign525a trong P525, run.py launch và run.py check cho P525 rồi P526, report.py ở từng thư mục.