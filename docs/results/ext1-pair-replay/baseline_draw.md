# B1, W0 và Gram có cùng gặp khó trên một bản vẽ?

[Mã đối chiếu](../../../experiments/ext1_pair_replay/baseline_draw_report.py) · [Số liệu](baseline_draw.txt) · [Chấm B1](../../../experiments/fixed_prefix_routing/replay.py) · [Chấm W0](../../../experiments/fixed_prefix_routing/compare.py) · [Đối chứng Gram](gram_common.md)

17/12/2026, `research/sketch-gate-divergence` nền e04f01ef40504c31c564b8cfdf6853175ac83488. Phân tích CPU hậu nghiệm trên kết quả Ext‑1 đã lưu, 14.179 sketch và 17.100 photo. Kiểm SHA-256 hai bản kê và tệp kết quả, thứ tự, lớp, nguồn và đường dẫn hai miền. Hai lần chấm B1 khớp trong 0,00003 AP từng dòng. Các tệp cũ chứa cả hệ có ảnh seen. So sánh chỉ lấy B1 chuẩn hai prompt 601 từ, k = 601, β = 30, W0 và tích B1 × W0. Các trường này được tính từ CLIP gốc và văn bản. Không đưa ảnh seen hoặc điểm kết hợp vào nhánh thị giác. Khoảng 95% từ 5.000 bootstrap cụm 25 lớp với seed 42, giữ gallery cố định.

| Hệ | mAP Ext‑1 | Δ với B1 |
|---|---:|---:|
| B1 đã sửa prompt |68,803|–|
| W0 từ phân phối trên 601 từ |74,587|+5,785 [2,583, 8,945]|
| Tích đã có B1 × W0 |74,668|+5,865 [3,619, 8,201]|
| Gram bất đối xứng |71,183|+2,381 [−2,226, 7,674]|

Hiệu tích trừ W0 là +0,080 [−0,840, 1,098]. Các mốc cũ không phải đóng góp mới. Điểm ở đây là Ext‑1, không thể lấy 73,50 trung bình nhiều bộ làm đối chứng trực tiếp.

Trong 35.852 cặp từ 2.499 nguồn, mỗi nguồn góp tổng trọng số 1 trước lọc, Gram và W0 đồng thuận ở 75,87% cặp không hòa. Theo trọng số chênh tuyệt đối AP của Gram, tỷ lệ là 91,25%. Có 16.838 cặp chênh ít nhất 10 điểm AP theo Gram. Đếm đều từng cặp, W0 đồng ý bản nào tốt hơn ở 89,02% [86,13, 91,54], hòa nhận nửa điểm. Đổi chuẩn lọc sang W0 có 13.234 cặp, Gram đồng ý 89,68%. Giữ cùng số ô phẳng còn 1.062 cặp chênh lớn theo Gram, mức đồng thuận 89,64%. Không suy tỷ lệ trùng ảnh sai từ thống kê thứ tự hai sketch. Hai hệ có thể đồng ý về độ khó và nhầm sang các lớp hoàn toàn khác nhau.
