# Vì sao bỏ từ ít phổ biến làm giảm AP dù độ phủ photo cao?

[Phép chia đôi](LEXICAL_TRANSFER_RESULTS.md) phát hiện mất 3,30 điểm Ext-2 khi chỉ giữ từ từng thắng của nửa khác ở cuối QG. Kiểm tra giả thuyết phần lớn mất mát do từ hiếm khi thắng trên photo nhưng đóng góp lớn cho truy vấn sketch. Giữ nguyên phép chia 42, QG, cách chấm và nhãn chỉ để đánh giá. Thí nghiệm này là chẩn đoán.

Trên mỗi nửa đích, tách các từ thành A (từng thắng ở nửa nguồn), B (từng thắng ở đích nhưng không ở nguồn), C (còn lại). Đo bốn thứ hạng A, A+B, A+C, A+B+C. Tính đóng góp AP đối xứng của B và C bằng trung bình của lợi ích khi thêm đầu và thêm cuối. Dùng thêm từ của đích là đối chứng hậu kiểm có quyền xem photo đích. Tách tiếp C theo việc từng nằm trong hai từ đầu của nguồn. Đối chứng chỉ dùng hai từ đầu của nguồn với cùng số từ phổ biến sau gộp. Kiểm tra điều này cả với photo mã hóa độc lập.

Theo lớp, báo số sketch, tỷ lệ photo mất từ đầu và phần chênh lệch AP. Theo từng sketch, đo từ có đóng góp lớn nhất cho tổng điểm gallery, bằng tích điểm sketch và trung bình điểm photo từng từ. So sánh chênh AP khi từ đóng góp mạnh nhất ở trong hoặc ngoài A. Đây là tín hiệu khả dụng không cần nhãn, chưa dùng chọn thuật toán. Thống kê thêm tỷ lệ điểm thu hồi ở A cho photo đúng, chỉ để giải thích. Báo khoảng theo lớp như trước và ảnh hưởng khi bỏ một lớp. Không đổi mốc đánh giá, không dùng TU-Berlin.
