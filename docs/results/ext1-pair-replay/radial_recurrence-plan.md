# Mức thay đổi có lặp lại trên cùng ảnh ở các lớp chưa dùng để phân nhóm?

Ext‑1 phát triển, `research/radial-patch-moment` tại `e04f01ef`, 18/12/2026, CPU dùng [thứ hạng đã lưu](radial_crossing.md) từ T4. Phép đo trước phát hiện nửa ảnh gây nhầm nhiều đóng góp phần lớn mức tăng. Kiểm tra tiếp xem dấu thay đổi của từng ảnh có lặp lại trên lớp truy vấn khác ở cùng mức gây nhầm không.

Với lớp truy vấn a và lớp photo b khác a, chỉ dùng 23 lớp ngoài cả a,b để tính tần suất ảnh chen lên trước ảnh đúng ở F và R. Ghép các ảnh kề nhau trong b theo trung bình tần suất F,R trên các lớp ngoài. Gọi ảnh có tần suất giảm nhiều hơn từ F sang R là ảnh thứ nhất. Đo trên lớp a chênh đóng góp AP ròng và chênh mức giảm tần suất giữa hai phía. Mỗi photo có tổng trọng số 1 bằng ghép đủ từ hai đầu với trọng số 0,5 khi b lẻ, ảnh biên chưa ghép chia đều vào hai phía. Không đưa thông tin lớp hay thống kê này vào phương pháp. Kiểm tra bằng ghép theo tần suất F riêng để phát hiện phụ thuộc thang ghép. Báo độ lệch tần suất trước ghép và sau ghép. Bootstrap 25 lớp truy vấn ghép, 5.000 lượt, seed 42, có điều kiện trên cách ghép.

Chỉ giữ giả thuyết một thành phần thay đổi lặp theo ảnh khi cả hai thước đo có cận dưới dương cho cả hai cách ghép. Kết quả dương chưa đủ định danh tác nhân trong từng ảnh. Không bỏ bản trùng. Không tối ưu tiêu chí ghép.
