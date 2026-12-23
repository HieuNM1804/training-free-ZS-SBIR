# Moment điều kiện vượt mốc điểm, trượt điều kiện ổn định

[Giả thuyết và nguồn](mass-plan.md) · [Mã](../../../experiments/ext1_pair_replay/mass.py) · [Dữ liệu](mass.npz) · [Báo cáo](mass.txt) · [Kiểm tra](../../../experiments/ext1_pair_replay/mass_report.py)

Ext‑1 phát triển, 14.179 sketch, 17.100 photo, Tesla T4, `research/conditional-patch-moment` nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Không ảnh seen, không từ, một ảnh mỗi lần tính đặc trưng, kiểm chỉ một sketch và chia khối lượng trên cùng đặc trưng, không thay ảnh. Sai số khôi phục đầu đọc gốc dưới 1,32 × 10⁻⁷. Báo khoảng bootstrap 95% ghép theo 25 lớp, 5.000 mẫu seed 42, giữ gallery cố định.

mAP 71,633, P@100 78,477. Chênh với F zero-data +2,474 [1,278, 3,730], với lịch sử +2,243 [−0,144, 4,776], với Gram +0,449 [−0,055, 0,962], với B1 +2,830 [−1,627, 8,030]. Đọc đều đạt 67,682. Trong cặp cùng nguồn, chênh lợi ích so với Gram giữa bản có attention tập trung hơn và bản còn lại là +0,256 [0,118, 0,401]. Điều này phù hợp dự đoán, chưa chứng minh tổng quát hóa. Loại do khoảng với mốc lịch sử chứa 0. Không thử số mũ khác.
