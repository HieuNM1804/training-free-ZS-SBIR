# Mức dao động hay sự đồng hướng giữa các hệ?

22/12/2026 · `research/redraw-error-identity` · `4922e206` · [Thiết kế](role_idnorm-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bidnorm.py) · [Thống kê](../../../experiments/ext1_pair_replay/role_idnorm_report.py) · [Bảng đầy đủ](role_idnorm.txt)

**Bác dự báo chung.** Hiệu trùng trong [thử nghiệm trước](role_idloss.md) là nửa tích vô hướng của hai thay đổi. Chia hiệu này cho căn tích hai nửa bình phương độ dài, sau khi cân nguồn và trước khi tính khoảng tin cậy. Các số dưới là 100 lần cosine giữa hai ma trận hiệu. Ảnh đúng và sai được chuẩn hóa riêng.

| B1 và z | Ảnh đúng | Ảnh sai | Lớp sai | Ảnh sai trừ ảnh đúng [CI95] |
|---|---:|---:|---:|---:|
| Toàn bộ 35.852 cặp |58,48|50,27|67,91|−8,21 [−13,79, −1,64]|
| 2.499 cặp gần nhau nhất theo AP |24,96|40,33|59,17|+15,37 [9,17, 21,25]|
| 6.006 cặp giữ từ đầu của mỗi hệ |34,69|35,97|56,86|+1,28 [−4,96, 8,53]|

Hệ số chuẩn hóa phía ảnh sai là 30,22 so với 16,99 ở ảnh đúng trên đầy đủ cặp. Do đó mức thay đổi tuyệt đối lớn không chứng minh đồng hướng hơn. Khi ghép theo AP, hệ số ảnh đúng giảm còn 4,25 và ảnh sai còn 15,20. Cả B1/W₀ và W₀/z cũng có hiệu dương rõ ở nhóm ghép AP nhưng CI đầy đủ chứa 0. Ghép AP phụ thuộc chính đầu ra của hai hệ. Cần phân rã trên tập cặp cố định trước khi suy ra cơ chế.
