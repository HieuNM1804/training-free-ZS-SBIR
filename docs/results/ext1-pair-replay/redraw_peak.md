# Đối thủ mạnh nhất khác trung bình các lớp sai

[Kế hoạch](redraw_peak-plan.md) · [Đo bằng T4](../../../experiments/ext1_pair_replay/redraw_peak.py) · [Số liệu](redraw_peak.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/redraw_peak_report.py) · [Bootstrap](redraw_peak.txt)

Sketchy Ext‑1, `research/redraw-routing-factorial` gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. Đối với từng sketch, so trung bình cosine của các ô mang nét với photo cùng lớp trừ ảnh nguồn và với từng lớp sai. Thắng nếu vượt cả 24 lớp sai. Mất AP theo đầu đọc F cố định ở block cuối trên toàn bộ gallery có cả ảnh nguồn. Sai lệch biên trung bình tái lập tối đa 6,99 × 10⁻⁸. Bootstrap ghép 25 lớp, seed 42, 5.000 lượt, giữ gallery.

| Block 9 → 11 | Tỷ lệ truy vấn | Mất AP trên toàn tập và CI 95% |
|---|---:|---:|
| Thua → thua | 17,98% | 14,33 [11,10, 17,65] |
| Thua → thắng | 25,09% | 6,02 [3,95, 8,35] |
| Thắng → thua | 4,19% | 3,11 [1,73, 4,75] |
| Thắng → thắng | 52,73% | 7,38 [5,47, 9,48] |

Trong 14,33 điểm ở dòng đầu, 6,87 điểm thuộc về các truy vấn có cùng lớp đối thủ ở hai đầu. Chỉ 3,96 điểm là tổn thất gán trực tiếp cho photo của đối thủ cuối. Nếu giữ đối thủ cuối cố định ở cả hai đầu, mức mất nhóm thua cả hai lần giảm còn 11,85. Trên toàn bộ sketch không thể khẳng định nhóm thua hai lần chiếm đa số. Riêng nhóm thiếu từ có ghép nguồn, nó chiếm 38,91 trên 63,20 điểm mất và vượt một nửa 7,31 [1,88, 12,82]. Cùng nhóm ấy thắng ở cả hai đầu chỉ 26,12% khi đối chiếu lớp mạnh nhất dù [thắng 88,27%](redraw_depth.md) nếu đối chiếu trung bình. Không xem phần mất AP là mức có thể lấy lại. Đầu đọc giữa mạng có thể chưa phù hợp với gallery cuối.
