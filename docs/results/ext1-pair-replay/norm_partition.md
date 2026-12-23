# Phần thay đổi điểm trong lớp photo chủ yếu đến từ tử số

[Kế hoạch](norm_partition-plan.md) · [GPU](../../../experiments/ext1_pair_replay/norm_partition.py) · [CPU](../../../experiments/ext1_pair_replay/norm_partition_report.py) · [Dữ liệu](norm_partition.npz) · [Thống kê](norm_partition.txt)

Sketchy Ext‑1 phát triển, cùng nền và nhánh như kế hoạch, Tesla T4. Xét riêng thay đổi W trong [phân rã trước](partition_ap.md), áp dụng W trước. W cần nhãn photo và nhiều sketch khác. Các thay đổi dưới đây chỉ mô tả chẩn đoán, không phải hiệu quả phương pháp đơn ảnh.

| Phân bổ tương tác của tích | Tử số A | Mẫu số N | A−N và CI 95% |
|---|---:|---:|---:|
| Cho A |1,817|0,121|1,696 [1,285, 2,105]|
| Chia đều |1,810|0,128|1,683 [1,289, 2,078]|
| Cho N |1,803|0,134|1,669 [1,292, 2,049]|

Cả ba phép thử cho A lớn hơn N ở 24/25 lớp. Khi chia đều, A có CI [1,365, 2,283] và N có CI [−0,031, 0,299]. Tổng là 1,938 [1,383, 2,529]. Sai lệch AP tối đa khi đối chiếu hai đầu với lần trước là 2,14 × 10⁻⁵, do tính lại mẫu số trước L2. Chuẩn hóa không giải thích phần lớn thay đổi này. Chưa thể đồng nhất tử số với ngữ nghĩa của vật thể.
