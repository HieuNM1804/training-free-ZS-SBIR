# Phạm vi và tiền lệ của P199

Cập nhật 26/12/2026. Text encoder đóng băng được phép tham gia tạo đặc trưng cho từng ảnh. Không chạy B1/Z. Giữ nguyên một cosine, một sketch, từng photo độc lập. Không cần tên lớp, prompt hoặc từ điển. Ảnh và chữ đều đến từ checkpoint OpenAI CLIP ViT-B/32 đã khóa.

- [IsoCLIP, Magistri và cộng sự, CVPR 2026](https://arxiv.org/abs/2603.19862). Theo S10, trên ViT-B/32 giữ 312 trục giữa sau khi bỏ 150 đầu, 50 cuối trong SVD mỏng của tích hai projector. Thử riêng trên CLS và FP. Nhánh isoclip-concept-bridge-v1 cũ đã dùng biến đổi phổ cho một bài toán khác.
- [Gandelsman và cộng sự](https://arxiv.org/abs/2406.04341). Phân tích tương tác bên trong CLIP. Dùng làm cơ sở xem xét nội dung từ từng head. Không khẳng định là người đầu tiên phân tích head.

## Giới hạn

Mỗi head có bản đồ H từ nhiễu chuẩn hóa qua gain LN, value, output, trừ tâm, gain cuối và projector. A, B là tổng HᵀH của hai encoder đã chuẩn hóa trace. Đây là mô hình đầu vào đẳng hướng, độc lập giữa các head. Nó bỏ qua trọng số attention thật, MLP chữ, bias và độ lệch chuẩn phụ thuộc ảnh. Không diễn giải như covariance đo được trên dữ liệu.

Dùng X dương giải XAX=B rồi biểu diễn FP bằng căn X trước cosine. Đây là phương trình cân bằng quen thuộc. Điểm cần kiểm là chọn Gram theo head có thực sự giúp thứ hạng và vượt các đối chứng hay không. White dùng B=I/512 nên nhân A mũ −1/4 đến một hệ số, chỉ là đối chứng bỏ chữ. Tied cho mọi head cùng nhận một tín hiệu đầu vào.
