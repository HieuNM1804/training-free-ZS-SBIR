# Bỏ ưu tiên riêng của mỗi photo vẫn quan sát được mất phân biệt nguồn

18/12/2026 · `research/patch-mlp-secant` · e04f01ef · T4 · Ext‑1 phát triển · [Kế hoạch](role_assignment-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_assignment.py) · [CPU](../../../experiments/ext1_pair_replay/role_assignment_report.py) · [Bảng](role_assignment.txt) · [Dữ liệu](role_assignment.npz)

Dùng điểm trước làm tròn và hòa nửa phiếu. Ở mỗi cặp nguồn, xét mọi cặp bản vẽ của chúng và tính hiệu tổng điểm ghép đúng trừ ghép chéo. Mỗi nguồn đóng góp đều. Không có sketch khác tham gia trích xuất hoặc truy hồi. Dùng 2.500 nguồn sau khi chấm toàn gallery. Lấy lại lớp 5.000 lần seed 42. Khi so khác lớp dùng tích số lần lấy hai lớp, cùng lớp dùng số lần lấy một lớp.

| Tỷ lệ ghép đúng (%) | M | log K | Chênh và CI95 |
|---|---:|---:|---:|
| 123.750 cặp nguồn trong lớp |64,288|61,919|−2,370 [−3,538, −1,267]|
| 3.000.000 cặp khác lớp |99,123|99,625|+0,502 [0,295, 0,793]|

[Phân rã J](role_jensen.md) cho D(log K)=D(M)+D(J) vì C(g) triệt tiêu. Bất biến khi thêm hằng số riêng theo sketch hoặc photo vào log điểm. D(J) trung bình −0,0929 [−0,1412, −0,0450] trong lớp và +2,068 [1,657, 2,477] khác lớp. Cùng chiều ở tỷ lệ thắng. Kết quả không loại trừ hiệu ứng của ưu tiên photo trên AP. Đây là dấu hiệu mất tương ứng ở phép so log điểm. Không suy rộng sang mọi biến đổi đơn điệu hoặc mọi backbone.
