# Khi thay trọng số từ đầu không thể sửa mọi cặp đảo hạng

[Kế hoạch](word_vote-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/word_vote.py) · [Mã CPU](../../../experiments/ext1_pair_replay/word_vote_report.py) · [Dữ liệu](word_vote.npz) · [Bootstrap](word_vote.txt) · [W0](word_collision.md)

Sketchy Ext‑1 phát triển, T4, nhánh và commit trong kế hoạch. Lấy mẫu độc lập hai lần, 2.048 lượt cho mỗi sketch mỗi lần, 14.179 sketch. Giữ tất cả 17.100 ảnh kể cả trùng. Tổng khối lượng cặp khi cả hai ảnh khác từ đầu có sai lệch lấy mẫu −0,000294 điểm với phép đếm chính xác.

Gọi H là phần đóng góp của từ có xác suất lớn nhất trên sketch và R là tổng phần còn lại. Tại một cặp đảo hạng, so điểm của ảnh sai trừ ảnh đúng ở H và R. Khi cả hai hiệu dương, mọi tổ hợp không âm khác 0 của H và R vẫn ưu tiên ảnh sai. Khi chỉ H dương, phải giảm tỷ lệ H/R mới có thể sửa cặp. Khi chỉ R dương, phải tăng tỷ lệ. Đây là lập luận về thứ tự từng cặp khi giữ nguyên photo, danh tính từ đứng đầu và phân phối có điều kiện của các từ khác.

| Giá trị dương | Điểm mAP mất theo thứ tự W0 [95%] |
|---|---:|
| Cả H và R |10,590 [8,124, 13,526]|
| Chỉ H |4,280 [3,309, 5,339]|
| Chỉ R |10,543 [6,305, 15,836]|

Trong 58.077.184 lượt có 3 trường hợp cả hai hiệu âm khi tính lại bằng float64 so với xếp hạng float32. Tách riêng các trường hợp này. Phân tích bổ sung tìm thấy 99,82% sketch có cả hai loại xung đột trong cả hai seed. Trung bình theo query, khối lượng nhỏ hơn của hai phía là 2,271 điểm. Cộng với trường hợp cùng dương được 12,861 [9,796, 16,579]. Đây là khối lượng lỗi với mẫu số hạng hiện tại. Khi đổi thứ tự, mẫu số cũng thay đổi nên không suy ra được cận mAP từ phép cộng này.
