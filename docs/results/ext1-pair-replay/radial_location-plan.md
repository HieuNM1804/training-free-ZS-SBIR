# Biên lớp và hình dạng phân bố điểm trong từng lớp

18/12/2026, `research/radial-patch-moment` tại `e04f01ef`. Ext‑1 phát triển. Tiếp nối [phép đo theo nguồn](radial_quad.md) bằng phân rã [giữa và trong lớp](partition_ap.md) trên đủ 14.179 × 17.100 cặp. Đây chỉ là phân tích sau khi tính hai ma trận cosine F và R độc lập. Nhãn và thống kê gallery không tham gia đặc trưng, phương pháp hay chọn trọng số. Không dùng điểm lai làm ứng viên.

Với mỗi truy vấn, tách điểm của từng photo thành tâm lớp, độ lệch phía dương và độ lệch phía âm. Trừ trung bình toàn hàng và chia cho RMS độ lệch trong lớp trên toàn hàng, tránh gán khác biệt thang đo cosine cho thay đổi độ phân tán. Đối chứng dùng độ lệch chuẩn toàn hàng thay RMS. Đổi từng thành phần giữa F và R, tính AP đủ 8 tổ hợp cho mỗi hệ đơn vị. Quy thay đổi AP cho từng thành phần theo trung bình sáu thứ tự thay. Kiểm AP hai đầu so lưu trữ. Không loại hay gộp ảnh trùng.

Nếu thay tâm lớp có đóng góp lớn hơn tổng hai độ lệch với cận dưới dương ở cả hai hệ đơn vị, ưu tiên phân biệt tâm lớp. Nếu ngược lại với cận trên âm, ưu tiên phân bố điểm trong lớp. Nếu đổi kết luận theo thang đo, ghi chưa phân biệt. Đo thêm chênh hai độ lệch, tỷ lệ đúng ở cấp lớp, biên với lớp âm gần nhất theo RMS. Bootstrap ghép 25 lớp truy vấn, 5.000 lần, seed 42. Kiểm tra riêng 2.032 truy vấn liên tiếp sai ở năm trạng thái. Không đưa nhãn vào tác vụ suy luận.
