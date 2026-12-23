# Ghép ảnh ở cùng điểm F và độ tăng của phép chiếu

[Kế hoạch](matched_read-plan.md) · [T4](../../../experiments/ext1_pair_replay/matched_read.py) · [Dữ liệu](matched_read.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/matched_read_report.py) · [Bootstrap](matched_read.txt)

Ext‑1 phát triển, Kaggle T4, `research/ordinal-sketch-projection`, gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. Với [ảnh cùng lớp đã ấn định](one_direction.md), tìm một ảnh sai khớp hai tọa độ. 3.296/14.179 sketch đạt sai khác tối đa 0,001. Chênh tuyệt đối trung bình lần lượt 0,000399 và 0,000400. Đặt ảnh sai lên đầu và ảnh đúng chọn hướng xuống cuối ở cả ba cách xếp. Các ảnh còn lại giữ thứ tự do từng hướng tạo ra.

| Tập | F ép hạng | Hướng từ ảnh đúng | Hướng từ ảnh sai | Chênh hai hướng, CI 95% |
|---|---:|---:|---:|---:|
| Khớp hai tọa độ |35,027|39,119|31,471|+7,648 [6,538, 8,908]|
| Toàn bộ, kể cả ngoài vùng khớp |68,461|72,613|64,623|+7,990 [6,210, 9,988]|

Chênh dương 25/25 lớp. Hướng từ ảnh đúng hơn F ở tập khớp +4,092 [3,171, 5,040]. Bootstrap ghép theo lớp 5.000 lần, seed 42. Khớp hai điểm vẫn có thể dẫn tới các hướng có khả năng phân biệt rất khác nhau. Tập khớp khó hơn nhiều (F tự nhiên 35,365). Không kiểm soát mọi đặc tính nội dung hoặc bản trùng. Không suy ra nguyên nhân ngữ nghĩa hay hiệu quả suy luận không nhãn. Các điểm trên chỉ phục vụ đối chứng. [Đối chiếu hạng nguồn và đối thủ mạnh nhất](pair_barrier.md).
