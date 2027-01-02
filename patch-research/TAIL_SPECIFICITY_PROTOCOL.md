# Khi các từ đầu chọn nhầm, phần sau có đổi được quyết định?

Hậu kiểm [hai nửa](STABLE_TERMS_PROTOCOL.md), mở rộng [P1093](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/a9051386/image-text/P1093/README.md). Chỉ tính từ có AP chính ≥50 và P@200 ≥50 cho một lớp. So với xét riêng AP. Loại toàn bộ tên đích khỏi phiếu. Chia số phiếu cho tổng từ đạt của lớp.

Trong nửa A, lấy lớp sai có tỷ lệ phiếu cao nhất trong 32 từ đầu Q. Khi đối thủ đó thắng nghiêm trên top 32 ở cả A,B, đo phần sau 33–512 có thắng lại trên B và thắng mọi lớp sai hay không. Đảo chiều. Cận tăng nếu sửa hoàn hảo riêng các ca lật ngược, còn lại giữ P376. Dừng nếu dưới +5. Tách nhóm tên sau 32. Chỉ dùng nhãn khi đánh giá.
