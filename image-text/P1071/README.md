# P1071 · Giữ tổng attention trên mỗi patch, thay phân bổ giữa các head

**Loại.** Ext‑1 gồm 300 sketch với AP toàn gallery. Ext‑2 gồm 252 sketch với AP@200. Đây là hai mẫu phát triển, mỗi lớp 12 sketch khác nguồn, giữ đủ photo. Chạy Kaggle qua `research.ipynb`.

| Phép đo | Ext‑1 | Ext‑2 |
|---|---:|---:|
| DD | 75,37 | 79,13 |
| P376 | 75,18 | 80,06 |
| Phân bổ theo query tự nhiên, tổng theo F49 | 75,34 | 78,41 |
| Tráo head | 75,17 | 79,73 |
| Phân bổ theo F49, tổng theo query tự nhiên | 75,26 | 80,39 |

So với P376, thay đổi +0,15 [−0,25, 0,61] / −1,64 [−2,96, −0,35]. So với tráo head, +0,17 [−0,77, 1,07] / −1,32 [−3,07, 0,40]. CI 95% ghép cụm lớp. Không có bằng chứng lợi ích của cách phân bổ đề xuất. Khác P432 ép đều độ phủ, phép này giữ tổng của từng patch từ F49. Phép chiếu KL là kỹ thuật có trước.

Lần a dừng trước chấm vì hai đối chứng cùng tên. Lần b đổi tên thành OppBudget. Xem [kiểm tra](rank_audit.csv), đổi thứ tự gallery làm đổi metric tối đa 0,188 điểm trong probe. Chạy `python report.py ph1071b` và `python rank_check.py` như P1069.
