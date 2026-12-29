# P662–663 · Phản ứng của MLP trước thông điệp patch

Giữ nguyên sketch DD, CLIP ViT-B/32, 32.875 từ, beta 90. Chỉ thay cách đọc photo. Gọi c là CLS trước cập nhật attention cộng các hằng số bias, m là cập nhật từ 49 patch, G(x) = x + MLP(LN(x)). Đọc G(c+m) − G(c), trừ trung bình kênh, nhân gain LN, chiếu rồi chuẩn hóa. So với P495, MLP được tính lại cả khi thiếu m. Đây là phép thử trên biểu diễn, cùng một ảnh RGB.

[P662](results662.csv) trên mẫu 1.000 / 840, đủ gallery, giảm 0,529 [−1,808, 0,846] / 3,009 [−6,545, −0,160] so với DD. Bỏ hẳn m mất 8,799 / 4,923. Phản ứng có ngữ cảnh thua tiền tố cố định 1,893 trên Ext‑1, chênh Ext‑2 có CI chứa 0. Không đạt [tiêu chí](plan.md).

[P663](results663.csv) chỉ chẩn đoán. Nếu dùng nhãn để chọn riêng từng truy vấn, thêm cách đọc mới vào DD và FP tăng tối đa 0.130 / 1.243. Không dùng oracle để suy luận. Chạy report662.py và report663.py từ NPZ cùng P643/d651. Bootstrap ghép cụm lớp 10.000 lượt seed 42, hai split phát triển. Chưa chấm toàn tập.
