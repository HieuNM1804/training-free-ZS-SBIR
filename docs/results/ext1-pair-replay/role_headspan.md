# Phần tương tác theo vị trí tập trung vào một hướng chung

18/12/2026 · research/patch-head-dependence · e04f01ef · T4 · Sketchy Ext‑1 phát triển · [Kế hoạch](role_headspan-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_headspan.py) · [CPU](../../../experiments/ext1_pair_replay/role_headspan_report.py) · [Số liệu](role_headspan.txt) · [Dữ liệu](role_headspan.npz)

Giữ cố định A+B+G trong [phép tách theo vị trí](role_orientation.md). Chỉ can thiệp vào L, phần đồng biến giữa nội dung chung và chi tiết patch. L₁ chiếu lên một hướng trong 49 vị trí, lấy tổng attention của 12 head chia căn chuẩn thông điệp từng patch rồi trừ trung bình. L₂ là phần trực giao còn lại. Cả hai vẫn dùng đủ 12 head. Giữ nguyên RGB, 14.179 sketch và 17.100 photo gồm cả ảnh trùng.

| Phần giữ lại của L | mAP | P@100 | Thắng nguồn (%) |
|---|---:|---:|---:|
| Không có |71,149|77,232|62,140|
| L₁ |72,462|78,098|62,364|
| L₂ |71,435|77,348|62,175|
| Toàn bộ L |72,526|78,078|62,376|

L₁ hơn L₂ 1,027 mAP [0,560, 1,537], thắng 22/25 lớp. Tác dụng trung bình qua hai thứ tự thêm vào là +1,202 [0,733, 1,707] cho L₁ và +0,175 [−0,148, 0,562] cho L₂. Tương tác −0,222 [−0,341, −0,125]. Chênh lệch thắng nguồn giữa hai nhánh còn bất định. CI95 ghép 25 lớp, 5.000 lần, seed 42.

Hướng chung giữ 41,76% năng lượng HU ở photo và 47,25% ở sketch. Sai số tách tối đa 6,94 × 10⁻¹⁶. Giả thuyết L₂ chiếm ưu thế bị bác bỏ. Chỉ giữ L₁ kém R 0,064 mAP [−0,406, 0,239] và kém CR 0,146 [−0,601, 0,291]. Loại cả hai cấu hình. Chưa kiểm định tương đương. Hướng chung phụ thuộc cả attention lẫn chuẩn thông điệp. Cần kiểm tra hai yếu tố độc lập trước khi quy lợi ích cho chọn vùng hay hình dạng.
