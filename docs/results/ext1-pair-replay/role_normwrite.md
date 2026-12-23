# Chuẩn hóa có làm giảm mAP ở phía photo?

18/12/2026 · research/photo-output-normalization · e04f01ef · T4 · Ext‑1 phát triển · [Kế hoạch](role_normwrite-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_normwrite.py) · [CPU](../../../experiments/ext1_pair_replay/role_normwrite_report.py) · [Số liệu](role_normwrite.txt) · [Dữ liệu](role_normwrite.npz)

Giữ sketch ở CLS cuối, chỉ thay đường đọc photo, RGB chuẩn, không bỏ trùng. Gọi y là vector sau chiếu đã nhân lại độ lệch chuẩn của LayerNorm, n là độ dài y. Mốc 0 trước MLP cuối và mốc 1 sau MLP. Hai cấu hình chéo chỉ dùng để phân tích. Đã kiểm tra lại cả hai đầu theo thang gốc và đối chiếu từng lớp với [thí nghiệm trước](role_bridge.md).

| Vector photo | mAP theo tích vô hướng | mAP qua từ z |
|---|---:|---:|
| y₀/n₀ |35,559|76,468|
| y₀/n₁ |32,681|76,428|
| y₁/n₀ |23,789|77,967|
| y₁/n₁ |30,161|78,014|

**Bác bỏ giả thuyết mẫu số gây phần lớn thiệt hại.** Đổi n₀ sang n₁ với y₁ giúp +6,372 [3,481, 9,437] nhưng với y₀ cho −2,878 [−6,379, 0,393]. Mức tương tác +9,250 [6,975, 11,555]. Bình quân qua hai thứ tự, phần do thay y là −7,145 [−11,065, −3,572], phần do thay n là +1,747 [−1,191, 4,712]. Ở z, tác dụng trung bình của mẫu số là +0,004 [−0,089, 0,100]. Các CI95 lấy mẫu lại theo 25 lớp 5.000 lượt seed 42. Phân rã phụ thuộc quy ước về độ dài vector và gồm cả tác dụng của bias LayerNorm. Chưa xác định neuron hoặc thuộc tính thị giác cụ thể gây lỗi.
