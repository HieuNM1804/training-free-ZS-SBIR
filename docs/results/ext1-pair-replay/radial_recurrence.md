# Hiệu ứng trên cùng photo có lặp lại giữa các lớp truy vấn?

18/12/2026, `research/radial-patch-moment` trên `e04f01ef`, CPU dùng dữ liệu T4 trên Ext‑1. [Kế hoạch](radial_recurrence-plan.md) · [Mã](../../../experiments/ext1_pair_replay/radial_recurrence_report.py) · [Số liệu](radial_recurrence.txt) · [Nguồn dữ liệu](radial_crossing.md)

Với mỗi lớp truy vấn a, ghép cặp các ảnh sai cùng lớp b theo mức gây nhầm trên 23 lớp còn lại. Trong mỗi cặp, chia hai phía dựa trên thay đổi F sang R ở 23 lớp đó, rồi đo ở lớp a. Giữ trọng số của mọi photo kể cả khi số ảnh lẻ và khi hòa. Đây là kiểm tra hậu nghiệm. Không dùng ghép cặp khi truy hồi.

| Tiêu chí ghép | Chênh đóng góp mAP | Chênh mức giảm đảo hạng, điểm phần trăm |
|---|---:|---:|
| Mức gây nhầm trung bình F và R | +1,085 [0,843, 1,361] | +1,139 [0,877, 1,426] |
| Mức gây nhầm F | +0,638 [0,427, 0,897] | +0,994 [0,755, 1,260] |

Khi ghép theo F, chênh tần suất gây nhầm trung bình giữa hai ảnh giảm từ 0,02773 xuống 0,00025. Chênh đóng góp AP còn dương 24/25 lớp. Có thành phần lặp lại ở cấp ảnh sau khi kiểm soát mức nhầm ban đầu. Đây chưa phải bằng chứng về cơ chế thị giác cụ thể. Khoảng bootstrap ghép 25 lớp, 5.000 lượt seed 42, cố định gallery và ghép cặp.

[Kiểm tra hai nguyên nhân ở cấp photo](radial_cancel.md).
