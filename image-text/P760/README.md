# P760 · Đồng thuận từ trên hai bản vẽ chưa dự đoán được mô tả tốt

[Thiết kế](plan.md) · [Điểm](results.csv) · [Các thay đổi AP riêng P720](../P720/search.csv). Dùng liên kết trên 83 lớp tham chiếu. Không cần biết hai tác giả có khác nhau hay không. Không đưa câu đã chọn vào cấu hình chính thức.

Với mỗi tên có năm mô tả photo ở P720, tính tương quan hạng giữa thay đổi điểm dự đoán ảnh nguồn và thay đổi mAP hai tập. Lấy trung bình trên 19 tên. Dùng đồng thuận cho 0,137 [−0,126, 0,395], bản riêng 0,384 [0,163, 0,579], tráo cùng lớp 0,305 [0,047, 0,542]. Chênh lệch ghép so với bản riêng −0,247 [−0,411, −0,100]. Khi chọn câu có dự đoán tốt nhất cùng lựa chọn giữ mặc định, trung bình thay đổi AP của lớp khi chỉ thay một tên đạt −0,159 [−0,369, −0,009]. Loại P760. Chỉ chẩn đoán, chưa có kết quả toàn tập. Độ lệch dự đoán giữa hai lần tính độc lập dưới 4e−9. Chạy report.py từ thư mục này để tái lập.
