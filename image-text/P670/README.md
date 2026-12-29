# P670–671 · Cùng cơ cấu lớp ảnh sai ở hai chiều

So hai chiều DD và FP ở photo, dùng sketch DD. Giữ nguyên mọi photo. Trong từng nửa tách theo nguồn và cặp lớp, trọng số so sánh là khối lượng lỗi nhỏ hơn giữa hai chiều. Đo trên nửa truy vấn còn lại. [P670](results670.csv) dùng toàn bảng. [P671](results671.csv) chỉ xét phần thứ tự ảnh đúng chung trong top 200. Hai nửa đủ dữ liệu ở 24/25 và 20/21 lớp.

Chênh log đặc hiệu theo lớp là +1,022 và +1,068 ở chiều DD sang FP. Khoảng 95% của chênh giữa hai chiều là [0,800, 1,541] và [0,864, 2,033]. Khoảng của chênh đóng góp AP vẫn chứa 0. Không suy ra mức tăng mAP từ chênh log. Phép ghép chưa kiểm soát mức nhầm ban đầu hay danh tính ảnh. Tái lập với report670.py, report671.py và các tệp P664, P643. Bootstrap 10.000 lượt theo lớp, seed 42.
