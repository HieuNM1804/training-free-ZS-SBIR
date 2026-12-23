# Kiểm tra vai trò của một tên duy nhất trong thứ hạng đã chốt

18/12/2026 · Chỉ chẩn đoán trên Sketchy Ext‑1 phát triển · research/lexical-refinement-invariance, e04f01ef, Kaggle T4.

Sau khi đã có mAP, thấy ba lớp có chênh lớn nhất so với tích cũ chiếm phần lớn mức tăng và đều thiếu tên chính xác trong 601 từ. Đặt hai giả thuyết. Thứ nhất, không gian được mở rộng giúp liên kết các từ gợi nghĩa ngay cả khi không có tên lớp trực tiếp. Thứ hai, một tên đúng mới giải thích phần lớn thay đổi. Đo mức nhạy để phân biệt hai khả năng.

Khóa toàn bộ 33.121 tọa độ và điểm số. Với từng sketch, tìm tọa độ đóng góp lớn nhất cho tích với ảnh nguồn thực sự của nó trên toàn bộ từ điển. Không dùng tên lớp để tìm tọa độ. Kiểm tra cả chỉ số đứng thứ hai làm tham chiếu về mức tập trung. Phân rã đóng góp tuyến tính cho điểm của mọi photo. Tính AP phản thực sau khi trừ trực tiếp phần đóng góp của đúng tọa độ đó, giữ nguyên mọi thừa số chuẩn hóa và tất cả 17.100 ảnh. Đo riêng việc bỏ tọa độ mạnh nhất và mạnh thứ nhì. Không chạy lại encoder. Kiểm tra rằng phần đóng góp của một tọa độ luôn không âm và không lớn hơn tổng, trừ sai số số học.

Chỉ sau khi tính xong toàn bộ phản thực mới giải mã token, đối chiếu tên chính xác với tên lớp đã chuyển dấu gạch dưới thành khoảng trống. Báo tần suất trùng, đóng góp mAP theo lớp và theo nhóm tọa độ. Một từ trùng chính xác chỉ là cận dưới cho khái niệm, vì từ đồng nghĩa hay biến hình không được tính. Nếu mức tăng biến mất ở những truy vấn tự phát hiện đúng một tên vừa bổ sung, cần giới hạn tuyên bố về khả năng khái quát sang lớp thiếu tên.

Đây là phép phân tích có dùng cặp nguồn, hoàn toàn không phải thuật toán truy hồi hay cách chọn từ cho một ảnh mới. Không thay đổi leaderboard. Không gán chênh lệch cho hệ quả của việc loại từ khỏi bảng từ và chuẩn hóa lại. Thống kê dùng bootstrap 25 cụm lớp, seed 42, 5.000 lần.
