# Tách logit attention của CLS ở block 12

22/12/2026 · Ext‑1 phát triển, chưa chấm tập độc lập · [Kế hoạch](role_colmean-plan.md) · [Mã B1](../../../experiments/ext1_pair_replay/role_bcolmean.py) · [Mã Z](../../../experiments/ext1_pair_replay/role_ncolmean.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_colmean_report.py) · [Bảng đầy đủ](role_colmean.txt).

Cùng 14.179 sketch, 17.100 photo. Trong mỗi head chỉ thay phân bố trên 49 patch của hàng CLS và giữ nguyên xác suất tự đọc CLS. B lấy trung bình logit theo 49 hàng truy vấn patch, D lấy hiệu logit của CLS và B. Softmax từng thành phần riêng rồi đo mAP@all. Bootstrap ghép theo 25 lớp, 5.000 lần, seed 42.

| Hệ | Gốc | D | B | Δ D so gốc, CI95 | Δ B so gốc, CI95 |
|---|---:|---:|---:|---:|---:|
|B1|68,803|68,878|57,663|+0,075 [−0,263, 0,433]|−11,140 [−15,186, −7,742]|
|Z|75,101|75,060|63,779|−0,041 [−0,340, 0,261]|−11,322 [−15,151, −7,832]|

**Loại cả hai.** Trung vị theo sketch của phân kỳ Jensen–Shannon so với hàng CLS gốc, sau lấy trung bình qua head, là 0,0132 nat với D và 0,1059 nat với B. Độ lớn thay đổi chênh nhau nhiều. Mất 11 điểm khi chỉ đọc B chưa phân biệt được giữa phá vỡ định tuyến quan trọng và thay đổi quá lớn. Chưa thể nói rằng các token được nhiều hàng cùng chú ý gây lỗi. Không suy diễn sang photo hoặc các block khác.

Hậu kiểm có nhãn cho thấy chọn tốt nhất theo AP từng sketch giữa gốc và D chỉ có thể tăng 0,754 điểm ở B1 và 0,653 ở Z. Nếu cho phép chọn cả B thì trần tương ứng là 1,617 và 1,504. Không áp dụng lúc truy xuất. Không dò hệ số hay layer để cứu giả thuyết.
