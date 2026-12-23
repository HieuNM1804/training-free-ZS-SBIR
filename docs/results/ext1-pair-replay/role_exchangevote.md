# Đa số attention ở cặp từ gần nhau

22/12/2026 · research/blind-relative-anchors · 4922e206 · Ext‑1 phát triển · [Kế hoạch](role_exchangevote-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bexchangevote.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_exchangevote_report.py) · [Bảng](role_exchangevote.txt).

Trên 21.496 cặp khớp của Z, chọn giữa từ chuyển và đối chứng qua đa số dấu bốn lần ghi attention cho hiệu AP +1,01 [0,66, 1,46] so với ngẫu nhiên, +0,95 [0,61, 1,39] so với logit và +1,29 [0,85, 1,84] so với MLP. Trên 14.632 cặp B1, hiệu trước logit là +0,38 [−0,39, 1,14]. Chỉ Z qua điều kiện. Hai ứng viên được chọn dùng thông tin nguồn. Có thể tín hiệu đến từ thiên lệch theo tên. Chưa có bằng chứng xếp được cả từ điển khi không biết cặp. Sai số lớn nhất khi dựng CLS là 1,77e−7 và khi dựng hiệu logit Z là 7,91e−5.
