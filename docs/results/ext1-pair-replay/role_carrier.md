# Phần chung giữa các patch có phải là nhiễu cần bỏ?

18/12/2026 · research/patch-head-dependence · e04f01ef · T4 · Ext‑1 phát triển · [Kế hoạch](role_carrier-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_carrier.py) · [CPU](../../../experiments/ext1_pair_replay/role_carrier_report.py) · [Bảng](role_carrier.txt) · [Dữ liệu](role_carrier.npz)

Cố định attention của 12 head, tách value trước khi nhân attention thành trung bình 49 patch của từng head (U) và phần lệch khỏi trung bình (D). Giữ CLIP, ảnh RGB, mọi ảnh trùng và quy tắc gộp R. Sai số lớn nhất khi cộng lại thông điệp là 1,45 × 10⁻¹⁵. Không cộng chỉ số sau khi gộp vì R phi tuyến.

| Nội dung value | mAP | P@100 | Thắng nguồn (%) |
|---|---:|---:|---:|
| Đầy đủ |72,526|78,078|62,376|
| U |37,577|48,132|57,300|
| D |70,887|77,472|61,316|

Bỏ U giảm 1,639 [0,716, 2,636] mAP và 1,060 [0,737, 1,402] điểm phần trăm thắng nguồn. Đối chứng trừ trung bình chỉ dùng sau chấm còn tăng 2,119 mAP ở D, so với 2,328 ở R. Giả thuyết giảm một nửa không đạt. Loại cả hai đầu đọc. Chưa thể gán U cho nền hoặc D cho nét. Khoảng 95% lấy mẫu lại theo 25 lớp ghép 5.000 lượt seed 42.
