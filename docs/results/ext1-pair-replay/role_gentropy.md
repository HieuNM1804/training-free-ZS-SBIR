# Khi bỏ γ, thứ tự tên và độ tập trung thay đổi theo hai cách khác nhau

23/12/2026 · `research/affine-temperature-cause` trên `4922e206` · 2 Tesla T4 · Ext‑1 phát triển · [Thiết kế](role_gentropy-plan.md) · [B1](../../../experiments/ext1_pair_replay/role_bgentropy.py) · [Z](../../../experiments/ext1_pair_replay/role_ngentropy.py) · [Bảng](role_gentropy.txt) · [B1 lưu](role_bgentropy.npz) · [Z lưu](role_ngentropy.npz) · [Replay](../../../experiments/ext1_pair_replay/role_gentropy_report.py)

So với LayerNorm gốc γc+β, dùng c+β. Giữ nguyên gradient tắt, RGB, CLIP B/32 và evaluator. Nguồn là tỷ lệ ảnh nguồn thắng ảnh khác cùng lớp, hòa tính nửa điểm. Tách hướng logit với độ tập trung bằng cách khớp entropy softmax riêng mỗi ảnh, sai số cực đại dưới 10⁻⁵ nat. Khi tách trên B1, gallery gốc cố định. Khi tách trên Z cả hai miền thay đổi. Hai đầu mút trùng dữ liệu trước từng truy vấn.

| Can thiệp | B1 mAP | B1 nguồn | Z mAP | Z nguồn |
|---|---:|---:|---:|---:|
| Gốc |68,803|63,534|75,101|61,004|
| Chỉ sketch |69,383|62,901|75,715|60,012|
| Chỉ photo |68,966|63,961|75,336|61,667|
| Cả hai |69,454|63,392|75,912|60,772|
| Đổi hướng, giữ entropy |69,342|63,095|75,714|60,127|
| Đổi entropy, giữ hướng |68,863|63,323|75,351|61,640|

Không qua điều kiện kết luận hướng logit quan trọng hơn entropy trên Z. Hiệu mAP +0,362 [−0,103 đến +0,808]. Trên B1 +0,479 [+0,108 đến +0,852]. Đổi riêng sketch so với riêng photo gây khác biệt nguồn trên cả B1 −1,061 [−1,436 đến −0,685] và Z −1,655 [−2,326 đến −1,010]. Cần kiểm tra hiệu ứng xếp cao cố hữu của photo. Ghép 25 cụm lớp, bootstrap 5.000 lượt seed 42, giữ nguyên 17.100 ảnh và 14.179 sketch. Đây là chẩn đoán.
