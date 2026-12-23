# Mất khả năng ghép cặp trong lớp khi đổi cách gộp

[Kế hoạch](mass_pairs-plan.md) · [Mã](../../../experiments/ext1_pair_replay/mass_pairs.py) · [Dữ liệu](mass_pairs.npz) · [Kiểm chứng](../../../experiments/ext1_pair_replay/mass_pairs_report.py) · [Toàn bộ kết quả](mass_pairs.txt)

17/12/2026. `research/conditional-patch-moment`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle Tesla T4, Ext‑1 phát triển. Giữ đủ 17.100 photo để xếp hạng. Với 14.179 bản vẽ của 2.500 nguồn, có 123.750 cặp nguồn cùng lớp và 4.014.710 tổ hợp bản vẽ của hai nguồn khác nhau. Cân bằng cặp nguồn trong mỗi lớp rồi cân bằng lớp. Khoảng 95% bằng bootstrap ghép 25 lớp, 5.000 mẫu, seed 42.

| Tỷ lệ ghép đúng | F | Gram | Moment điều kiện | Chênh moment với F, điểm phần trăm |
|---|---:|---:|---:|---:|
| Cosine | 71,136 | 68,000 | 69,058 | −2,078 [−2,521, −1,658] |
| Âm thứ hạng | 67,652 | 66,522 | 67,261 | −0,391 [−0,890, 0,035] |

Cộng hai biên trong phép ghép triệt tiêu mọi hằng số cộng theo từng query hoặc từng photo trên thang tương ứng. So F, moment thua ở cả 25 lớp theo cosine, 13/25 theo hạng. So Gram, moment phục hồi 1,058 điểm theo cosine và 0,739 theo hạng. Hiệu ứng phụ thuộc thang đo. Không quy chênh lệch cho nguyên nhân cụ thể ở patch khi chưa có đối chứng. Tỷ lệ ghép không phải mAP. Xem [phân bổ phần riêng theo thứ hạng](mass_bounded.md).
