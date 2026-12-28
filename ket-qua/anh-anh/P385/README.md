# P385 · Ghép mức thay đổi logit khi ngắt cập nhật

Trong 85 / 103 sketch bị cả bốn cách đọc P376 xếp tên đúng ngoài 512, khi cùng dùng vị trí ngắt do P370 chọn, lợi thế patch trừ CLS là +5,433 [2,382, 9,042] / +7,400 [5,333, 10,012] AP. Khi mỗi bên được chọn vị trí tốt nhất trên nửa gallery kia, chênh chỉ còn +1,596 [−0,636, 4,279] / −0,039 [−3,319, 3,903]. Trên mọi sketch có tên, chênh khi chọn riêng là +0,886 [0,329, 1,543] / +0,256 [−0,409, 0,927]. Không bảo vệ được kết luận ngắt patch tốt hơn ngắt CLS trên cả hai tập.

Đây là phân tích có nhãn, giữ xác suất tên và dãy trọng số, giữ mọi ảnh trùng, đo @all / @100 trên nửa gallery. Ghép độ lệch chuẩn thay đổi logit theo từng sketch và vị trí bằng phép co, kiểm tra sai số dưới 3e−6. Không ghép đồng thời góc, không suy ra bằng chứng tương đương hay quan hệ nhân quả từ CI chứa 0. Seed 42, bootstrap cụm lớp 10.000 lần. Chạy launch.py, fetch.py và report.py với cache P380.
