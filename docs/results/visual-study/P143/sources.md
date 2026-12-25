# P143 · Tiền lệ và điểm phân biệt

- [Darcet và cộng sự, ICLR 2024](https://arxiv.org/abs/2309.16588), hình 2 và phần 3. Tác giả tìm thấy một số token có chuẩn lớn và mang ngữ cảnh. Họ thêm register trong quá trình học. Chuẩn cuối không cho biết tác động của một lần cộng MLP. Do đó P143 giữ hướng patch, chỉ thay phần độ dài phát sinh trong lần cộng đó. Không thêm register và không gán patch chuẩn lớn là nền.
- [Baxevanakis và cộng sự](https://arxiv.org/abs/2603.25803) đánh giá lại kết luận về register trên nhiều kiến trúc, gồm OpenCLIP. Không thể coi kết quả của một checkpoint lớn là thuộc tính của ViT‑B/32. Vì thế phải dùng đối chứng tráo trên cùng ảnh và đo cả cặp hỏng.
- [Loshchilov và cộng sự, nGPT, ICLR 2025](https://arxiv.org/abs/2410.01131) chuẩn hóa trạng thái trên mặt cầu với các hệ số học. Flat kiểm tra riêng giả thuyết san bằng độ dài, không tái tạo nGPT. P143 thử bảo toàn tỉ lệ chuẩn có trước MLP và năng lượng sau MLP trong một ảnh. Bảo toàn này không chứng minh nguồn gốc chênh lệch theo miền.

Đầu đọc FP là đối chứng kế thừa. Nếu không vượt tráo khớp góc và Flat, không quy thay đổi điểm cho cơ chế độ dài. Không có chứng cứ ưu tiên phát minh.
