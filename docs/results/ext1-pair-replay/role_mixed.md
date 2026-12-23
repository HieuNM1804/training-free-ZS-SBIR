# Phần chung của các patch giúp nhờ tương tác với chi tiết

18/12/2026 · research/patch-head-dependence · e04f01ef · T4 · Ext‑1 phát triển · [Đăng ký](role_mixed-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_mixed.py) · [CPU](../../../experiments/ext1_pair_replay/role_mixed_report.py) · [Số liệu](role_mixed.txt) · [Dữ liệu](role_mixed.npz)

Cùng 49 patch, RGB và attention. Tách thông điệp m = u + d như [phép thử trước](role_carrier.md). Chia từng tích ngoài cho độ dài m trước khi cộng. A là tự tích của d, B là tự tích của u và X là tổng hai tích chéo. Tái tạo moment trước căn có dấu với sai số dưới 7 × 10⁻¹⁶. Không thay điểm truy hồi sau khi tính cosine.

| Thành phần | mAP | P@100 | Thắng nguồn (%) |
|---|---:|---:|---:|
| A |70,482|77,227|61,324|
| A+B |68,822|75,567|61,786|
| A+X |72,227|77,907|62,014|
| R đầy đủ |72,526|78,078|62,376|

Tác dụng của X là +1,745 khi chưa có B và +3,704 khi có B. Trung bình qua hai thứ tự, X cho +2,724 [1,945, 3,674] mAP và +0,640 [0,386, 0,925] điểm phần trăm thắng nguồn. B cho −0,681 [−1,606, 0,154] mAP. Hiệu đổi mẫu số D sang A là −0,404. Các thành phần cộng về hiệu R trừ D, không phải mức tăng so với R. Không cấu hình nào vượt R và CR. CI95 ghép 25 lớp, 5.000 lượt seed 42. Chưa tách được vai trò dấu và nội dung của u.
