# Chọn ô chỉ theo chi phí lỗi mới

[Kế hoạch](risk_oracle-plan.md) · [Báo cáo CPU](../../../experiments/ext1_pair_replay/risk_oracle_report.py) · [Dữ liệu T4](omission.npz) · [Bootstrap](risk_oracle.txt)

Sketchy Ext‑1 phát triển, `research/held-out-patch-order`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Thử nghiệm dùng nhãn, 14.179 sketch và 17.100 photo. Chọn một patch theo chi phí lỗi mới nhỏ nhất đạt 82,029, hơn F 12,870 [10,662, 15,279] và kém oracle AP 1,457 [1,081, 1,929]. Tỷ lệ cải thiện so oracle AP là 89,83%. Trong các cặp đã ghép theo lượng sửa và góc, chênh AP 6,307 trên mức tối đa 6,321. Có chung thành phần trong công thức với AP, cần [kiểm tra chéo](risk_split.md).
