# P381 · Kiểm soát góc dịch chuyển của CLS và patch

Ở nhóm 85 / 103 sketch ngoài 512 qua bốn cách đọc, ngắt patch tạo góc trung bình 0,651 / 0,658 radian, so với 0,296 / 0,294 khi ngắt CLS. Sau khi ghép từng cặp về góc nhỏ hơn, dùng cùng vị trí ngắt có nhãn từ P370, hiệu số patch trừ CLS chỉ còn +6,744 [3,344, 10,820] / +8,415 [6,025, 11,326] AP. Cho chọn vị trí riêng, chỉ còn +3,205 [0,496, 6,458] / +2,057 [−1,572, 5,664]. Trong hợp các lần ngắt, patch đưa được 1 / 1 tên về top 32, CLS đưa được 3 / 1. Không bảo vệ được giả thuyết patch luôn chiếm ưu thế. Khi xét hết 920 / 720 sketch có tên, lợi thế chọn riêng là +1,316 [0,686, 2,096] / +0,935 [0,181, 1,743]. Chuẩn độ lệch logit của patch còn lớn hơn, dù góc bằng nhau. Phép co ở đầu ra chưa ghép mức độ can thiệp tại đầu vào.

Chạy launch.py, fetch.py, report.py trong môi trường P380. Đánh giá @all / @100 trên hai nửa gallery như P370, giữ bản trùng, chẩn đoán có nhãn, CI ghép cặp theo lớp. Không dùng làm điểm phương pháp.
