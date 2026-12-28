# P247. Độ tin cậy của từ qua các head ở sketch

P236 cho thấy một từ có thể quyết định cả lỗi lẫn thứ hạng đúng. Kiểm định xem một vài head ghi logit lớn có làm sketch quá tự tin. Giữ Route ở hai miền, một từ điển 32875, beta 90. Phân rã đúng phần tuyến tính từ 12 head sau chiếu và chia theo norm gốc của ảnh. Giữ MLP, CLS, bias và norm. Trừ trung bình theo từ trong mỗi head. Với đóng góp r_hw, log moment dưới dấu ngẫu nhiên độc lập là sum_h log cosh r_hw. Trừ số đó khỏi logit gốc sketch rồi softmax. Đây là giả định null trên thành phần của logit, không đồng nghĩa forward lại bằng ngẫu nhiên hóa. Không sinh thêm ảnh.

Đối chứng gồm Gaussian cùng phương sai, xoay trực giao bảo toàn tổng theo head, xóa toàn bộ phần head, và khớp độ lệch chuẩn logit. Loại nếu tăng dưới 1,5 điểm trên một split hoặc không bền với bootstrap cụm lớp, hoặc không vượt xoay. Pilot 40 sketch/lớp cùng toàn gallery. Chưa khẳng định tính mới.
