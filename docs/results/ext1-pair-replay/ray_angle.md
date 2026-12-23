# Độ gần F chưa đủ để chọn patch

[Kế hoạch](ray_angle-plan.md) · [T4](../../../experiments/ext1_pair_replay/ray_angle.py) · [Dữ liệu](ray_angle.npz) · [CPU](../../../experiments/ext1_pair_replay/ray_angle_report.py) · [Kết quả](ray_angle.txt)

Ext‑1 phát triển, `research/ordinal-sketch-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Gần F nhất đạt 67,009 với patch, 68,829 với tiền tố. Thử khớp góc oracle có thiên lệch do chọn cực đại. Phép đối chứng không chọn theo AP ghép các cặp kề nhau theo cosine với F, chênh tối đa 0,001. Với 49.803 cặp patch từ 13.598 sketch, trung bình độ chênh AP tuyệt đối trong từng sketch là 3,302 [2,681, 4,075]. Chọn phía gần F chỉ hơn 0,022 [−0,076, 0,109]. Với 84.440 cặp tiền tố ở 13.771 sketch, kết quả lần lượt là 3,453 và 0,067. Bootstrap ghép 25 lớp, 5.000 lần. Giữ góc gần bằng chưa bảo toàn xếp hạng. Chưa chỉ ra một biến thay thế có thể chọn không nhãn.
