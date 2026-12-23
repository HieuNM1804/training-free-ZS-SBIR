# Khi từ có điểm cao nhất khác tên lớp

22/12/2026 · Sketchy Ext‑1 phát triển · [Thiết kế gốc](role_omitpanel-plan.md) · [Can thiệp](role_omitpanel.md) · [Mã hậu kiểm](../../../experiments/ext1_pair_replay/role_topblind_report.py) · [Số liệu](role_topblind.txt)

Chỉ sau chấm, xét truy vấn có tên đúng trong từ điển, từ đứng đầu sketch khác tên đúng, hai từ nằm ở hai nhóm khác nhau trong cả hai lần chia. Mất mAP được tính bằng AP trung bình khi bỏ từng nhóm trong 14 nhóm còn lại trừ AP khi bỏ nhóm đang xét. Chênh là mất do bỏ nhóm tên đúng trừ mất do bỏ nhóm đứng đầu. Trung bình hai lần chia rồi bootstrap 5.000 lần theo 25 lớp, seed 42. Các hàng dùng các tập con khác nhau.

| Baseline | Sketch | Mất khi bỏ nhóm đứng đầu | Mất khi bỏ nhóm tên đúng | Chênh và khoảng 95% | Chênh cân đều nguồn |
|---|---:|---:|---:|---:|---:|
| B1 |4.737|−0,92|10,59|11,52 [7,82, 16,19]|12,87|
| W₀ |4.332|−1,83|14,02|15,85 [9,76, 22,72]|17,63|
| Z |8.366|−0,25|10,67|10,92 [6,40, 16,65]|13,03|

Trên 9.508 truy vấn Z giữ cả trường hợp hai từ trùng nhóm, hai chênh lần lượt +10,72 và +10,24. Trên toàn tập Z, [bỏ hạng đầu chỉ phía sketch](role_sharedtop.md) làm giảm 3,76 điểm. So sánh khác tập con và khác can thiệp nên không suy ra có thể bỏ hạng đầu. Ngay trong nhóm khó của Z, bỏ nhóm từ đầu hại hơn ở một số truy vấn. Nhóm chứa tên lớp là nhóm gây mất AP lớn nhất ở 56,23% lượt, nhóm chứa từ đầu chỉ ở 11,59% lượt.

Chọn mẫu theo tên đúng thiên về từ có ý nghĩa với benchmark. Can thiệp loại cả nhóm, tác động lên cả hai miền ở Z và W₀. B1 giữ nguyên phép chiếu. Bằng chứng cho thấy tên có điểm thấp vẫn có thể chi phối truy hồi. Chưa giải thích được mức đóng góp riêng của sketch và photo. Bước kiểm chứng cần tách phép bỏ một phía và so với tên khác có cùng mức đáp ứng. Không dùng nhãn để chọn tên khi suy luận. Chưa có bằng chứng về gain của phương pháp mới.
