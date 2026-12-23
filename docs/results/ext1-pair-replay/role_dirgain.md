# Hiệu chỉnh độ khuếch đại hướng

23/12/2026 · `research/visual-direction-calibration` từ `4922e206` · Ext‑1 phát triển, 2 T4. [Kế hoạch](role_dirgain-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bdirgain.py) · [CPU](../../../experiments/ext1_pair_replay/role_dirgain_report.py) · [Bảng](role_dirgain.txt).

**Loại.** Chia logit đã trừ trung bình cho độ khuếch đại hướng s của từng từ rồi khôi phục chuẩn logit đã trừ tâm. Giữ nhiệt độ, phép chấm điểm và toàn bộ gallery. Cả ba baseline khớp từng AP và P@100. Đã kiểm tra đẳng cự, bảo toàn chuẩn, bất biến tịnh tiến và đổi tỷ lệ chung trên 256 đầu vào mô phỏng.

| Hệ | Gốc | Hiệu chỉnh | Hoán vị | Chia cả bán kính | Chênh với gốc [CI95] | Lớp tăng |
|---|---:|---:|---:|---:|---:|---:|
| B1 |68,803|68,854|68,673|68,894|+0,051 [−0,057, 0,171]|14/25|
| W₀ |74,587|74,467|74,604|68,213|−0,121 [−0,315, 0,070]|8/25|
| Z |75,101|75,486|75,149|63,442|+0,385 [−0,005, 0,803]|14/25|

Bootstrap 5.000 cụm lớp ghép seed 42. Ngay khi biết trước nên giữ gốc hay dùng hiệu chỉnh theo truy vấn, cận tăng trên Z chỉ 0,704. Chia thêm cho khoảng cách từ mỗi vector tên đến trung bình của từ điển làm Z giảm 11,659 và W₀ giảm 6,375 so với gốc. Không thể từ đó suy ra nên khuếch đại độ dài. B1 có miền và hệ tọa độ khác.
