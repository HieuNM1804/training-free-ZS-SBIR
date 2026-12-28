# P355 · Tách bốn nhóm từ

Hậu kiểm theo P353–354, có dùng nhãn để chọn trên nửa gallery. Đo trên nửa còn lại. Khi đã giữ khối lượng tên thật, mỗi đầu mút có cùng dãy xác suất cho các từ thay thế. Các nhóm được xác định theo 32 từ thay thế đầu, không tính tên. Hai đầu mút khớp P354 cho mọi truy vấn và mọi chiều chia. Kiểm tra tổng Shapley 16 tổ hợp.

Với 920/720 sketch thuộc lớp có tên, từ mới vào đóng góp +1,238 / +1,218 AP, từ rời +1,518 / +3,381, từ chung +0,666 / +1,219 và từ ngoài cả hai top 32 +3,916 / +4,332 trên tổng 7,338 / 10,150. Chênh mới trừ rời −0,280 [−0,866, 0,327] / −2,163 [−3,043, −1,289]. Không ưu tiên một trong hai theo tiêu chí đã khóa. Với tên ban đầu ngoài hạng 512, nhóm ngoài cả hai top 32 đóng góp 12,850 / 15,674. Chuẩn hóa ở các góc trung gian có thể làm thay đổi tỉ lệ với tên đúng. Chưa biết vai trò của các từ ấy ở photo.

Sau P354 trên Kaggle, chạy launch.py, fetch.py rồi report.py như hướng dẫn P353. Xem contrast.csv. Số liệu là AP chẩn đoán, không phải kết quả phương pháp.
