# Attention có dự đoán được phiếu trước khi nhân vào value?

[Kế hoạch](raw_vote-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/raw_vote.py) · [Dữ liệu](raw_vote.npz) · [Phân tích](../../../experiments/ext1_pair_replay/raw_vote_report.py) · [Bootstrap](raw_vote.txt)

Ext‑1 phát triển, T4, `research/patch-write-agreement`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Chỉ xét sketch có cả hai loại phiếu theo cả hai đầu đọc. Kiểm khớp AUC của phép đo trước từng truy vấn.

| Nhóm | Phiếu sau attention | Phiếu trước attention | Trước attention, ghép gần về lượng nét |
|---|---:|---:|---:|
| 1.326 sketch khó |0,6531|0,6535 [0,6127, 0,6935]|0,6388 [0,5977, 0,6762]|
| 12.842 sketch |0,7157|0,7111 [0,6860, 0,7331]|0,6747 [0,6466, 0,7000]|

Hiệu ứng vẫn còn khi bỏ attention khỏi cách tạo phiếu và khi giảm chênh lệch độ lớn biên của hai ô. Điều này chưa bảo đảm chọn đúng được tập ô để phục hồi AP. Không có kết luận nhân quả do key và value cùng được tính từ một trạng thái chung.
