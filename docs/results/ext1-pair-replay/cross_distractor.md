# Ảnh sai đứng đầu ở nhiều lớp sketch

[Kế hoạch và nguồn](cross_distractor-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/cross_distractor.py) · [Dữ liệu](cross_distractor.npz) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/cross_distractor_report.py) · [Thống kê](cross_distractor.txt)

Sketchy Ext‑1 phát triển, T4, `research/cross-class-distractor-audit`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Chỉ gắn cờ sau khi chấm F. Đối với lớp truy vấn đang xét, một photo có cờ nếu từng đứng đầu nhóm sai cho lớp khác. Giữ đủ 17.100 photo và cả 14.179 sketch. Có 1.405 photo từng đứng đầu nhóm sai ở ít nhất một lớp, trong đó 487 ở nhiều lớp.

| Chỉ số | Thực tế | Ghép lớp | Ghép lớp và từ photo |
|---|---:|---:|---:|
| Tỷ lệ đối thủ đứng đầu có cờ |53,62%|11,90%|26,27%|
| Chi phí AP của mọi đối thủ có cờ |6,550|3,180|4,257|

Chênh cuối là 2,293 [1,783, 2,850], dương cả 25 lớp, trong đó 2,271 nằm ở cặp khác từ đầu của sketch và photo. Riêng một ảnh sai đứng đầu chỉ đóng góp 0,237 điểm. Đo chi phí tại hạng hiện tại, không suy ra mAP có thể tăng bao nhiêu. Bootstrap ghép 5.000 lần seed 42, cố định gallery và cờ. [Kiểm tra mặt đúng](distractor_trade.md).
