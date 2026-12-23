# Dấu dự đoán từ head khác

Với mỗi head, dùng trung bình log attention của 11 head khác để dự đoán chiều tăng logit. Kiểm tra so với log attention của chính head và hướng đối chứng hoán vị bảo toàn vị trí trung tâm. Đo cosine giữa tổng thay đổi bậc nhất trên các head và hướng sửa lỗi đã loại query, tâm và kỳ vọng thứ hạng. Điều kiện cần cho giả thuyết là hiệu nhãn thật trừ hoán vị dương, vượt cả hai đối chứng ở hai nửa với khoảng ghép 95% dương. Không lấy dấu ngược khi thất bại. Không tính điểm phương pháp.
