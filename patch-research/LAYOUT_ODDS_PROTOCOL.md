# Khớp qua từ nào chỉ xuất hiện khi cả hai ảnh có bố cục?

[Thí nghiệm tổ chức nét](DIRECT_ARRANGEMENT_RESULTS.md) cho thấy cần bố cục khi đọc sketch. [Mẫu số một phía](INK_LIKELIHOOD_RESULTS.md) chưa cải thiện đồng thời hai split. [P959](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P959/README.md) cho thấy đối thủ thường được ủng hộ qua từ khác. [Nhánh cũ](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/0dde2583/docs/LAYOUT_WORD_PROTOCOL.md) ghép hệ số từng từ với thống kê toàn gallery. Lần này đo tương tác trên chính xác suất trùng từ của một cặp.

Tạo bản mất bố cục của mỗi ảnh bằng cách thay 49 vector vị trí bằng trung bình của chúng, giữ nguyên conv1, CLS và mọi phép đọc. Các trạng thái 1 có bố cục và 0 mất bố cục được tính độc lập trên Q sketch và B photo. Đặt Kij là tích vô hướng hai phân bố từ của P376 ở hai trạng thái i và j. Dùng một điểm kiểm định duy nhất

$$s=\log K_{11}-\log K_{10}-\log K_{01}+\log K_{00}.$$

Nếu Kij tách thành tích hai thừa số riêng cho từng trạng thái thì điểm bằng 0. K00 phục hồi phần phạt hai lần cho khả năng trùng từ khi chỉ có các mảnh rời. Cách đo này cũng có thể xóa bằng chứng hữu ích từ đối tượng nhận ra được ở một ô. Không gọi các K là xác suất khớp đúng lớp.

Kiểm tra bất biến khi xáo trọn bộ nội dung trước mã vị trí trung bình, kiểm tra khớp B thường, chấm một cặp riêng và trộn batch. Đối chứng gồm FP, P376, các trạng thái đơn, hai hiệu log một phía, bỏ hạng K00, thay cả hai ảnh đối chứng bằng một màu trắng cố định với vị trí trung bình. Đo mAP, P@K, tỷ lệ trắng top 200, hạng đúng đầu, 10.000 lần bootstrap lớp seed 42, cùng thứ tự gallery. Kiểm tra tỷ lệ chọn đúng của phần hiệu chỉnh ở các biên khác từ trội sát điểm P376 như [giao thức trước](WORD_SENSITIVITY_PROTOCOL.md). Chấm mọi cặp trực tiếp, không sàng ứng viên. Không dùng TU-Berlin. Chỉ theo đuổi nếu vượt các hiệu đơn và P376 trên cả hai split với bằng chứng CI dương và không chỉ do mẫu trắng. Không chỉnh hệ số để cứu kết quả.
