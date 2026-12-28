# P358 · Đối chứng theo tần suất xuất hiện của từ trong top 32 photo

Trong các cặp sau hạng 32 có biên khác 0, 85,38% / 85,79% vắng cả hai từ ở mọi photo cùng lớp. Theo định nghĩa biên, chọn từ phổ biến hơn trong những cặp này luôn bị chấm sai. Chúng đóng góp −4,49 / −3,54 điểm phần trăm, phần còn lại +0,78 / +0,71. Tổng khớp P357 cho mọi truy vấn. Nếu chỉ xét cặp có ít nhất một từ ở photo đúng lớp thì độ chính xác là 55,32% / 55,07%. Khi hai từ có số lần xuất hiện toàn cục bằng nhau, còn trung bình 58,9 / 61,4 cặp mỗi sketch và tỷ lệ đúng là 55,30% / 54,48%.

Biên có trọng số so với đổi nhãn lớp −0,83 [−3,96, 2,25] / +2,92 [0,08, 5,75]. Bác bỏ theo tiêu chí khóa. Độ chính xác điều kiện chỉ dùng hậu kiểm. Không có thay đổi cho thuật toán DD. Chạy launch.py, fetch.py, report.py sau P357, xem contrast.csv. Cột win, within_present và same_count_win là số điểm phần trăm trên mốc 50.
