# Cùng một hướng đọc trên toàn gallery

[Kế hoạch](one_direction-plan.md) · [T4](../../../experiments/ext1_pair_replay/one_direction.py) · [Dữ liệu](one_direction.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/one_direction_report.py) · [Bootstrap](one_direction.txt)

Ext‑1 phát triển, Tesla T4, `research/ordinal-sketch-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Giữ đủ ảnh trùng. Chọn theo nhãn một chỉ mục khác ảnh nguồn cho mỗi trong 2.500 nguồn, dùng lại cho mọi sketch cùng nguồn. Chiếu ảnh này lên nón của từng sketch và giữ hướng đó khi so với mọi photo. Đo AP theo lớp, đối chứng ghép 5.000 lần theo 25 lớp, seed 42. Các hàng bên dưới chỉ dùng phân tích lỗi.

| Ảnh chọn hướng | Chi phí cặp đã sửa | Cặp mới sai | Tác động ròng của cặp vẫn sai | Δ AP so F |
|---|---:|---:|---:|---:|
| Cùng lớp | 11,068 | 3,249 | −3,605 | +4,213 [3,441, 5,129] |
| Sai lớp | 5,782 | 18,409 | +3,859 | −8,768 [−11,200, −6,609] |

Các cặp vẫn sai có chi phí thay đổi vì hạng ảnh đúng đổi. Sai số tái lập AP dưới 0,000020 điểm. Đẩy riêng ảnh cùng lớp chọn hướng xuống cuối vẫn còn +4,093 [3,321, 5,011] trên F, dương ở 25/25 lớp. Không loại trừ bản trùng. [Ghép thêm hai điểm](matched_read.md) để kiểm soát khác biệt về độ giống ban đầu.
