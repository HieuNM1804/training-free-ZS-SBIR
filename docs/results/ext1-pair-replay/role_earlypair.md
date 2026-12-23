# Khác biệt giữa bản vẽ cùng nguồn đã xuất hiện trước block cuối

22/12/2026 · [Kế hoạch](role_earlypair-plan.md) · [Tính toán](../../../experiments/ext1_pair_replay/role_earlypair_report.py) · [Bảng](role_earlypair.txt). Dùng mọi cặp bản vẽ cùng nguồn có AP khác nhau khi tìm sketch nguồn khác qua CLS. Không dùng photo để chọn chiều cặp. Có 35.852 cặp trong 2.499 nguồn. Lấy trung bình đều cặp trong nguồn, nguồn trong lớp rồi đều 25 lớp. Bootstrap ghép 5.000 lần, seed 42.

| Nơi xác định bản dễ hơn | Chênh AP thật B1 | Chênh AP thật Z | Chênh lệch giữa hai bản tăng bao nhiêu khi đọc sau attention 12 với ứng viên sketch | Với ứng viên photo |
|---|---:|---:|---:|---:|
| Sau MLP 10 |10,06 [8,02, 12,28]|10,17 [8,60, 11,86]|−2,36|+5,83|
| Sau MLP 11 |14,78 [12,41, 17,32]|14,56 [12,86, 16,39]|−2,03|+8,66|

Chênh AP của hai hệ cùng dương cả 25 lớp. Các giá trị này là chênh lệch quan sát, không phải mức tăng do thuật toán. Hai cột cuối thay biểu diễn ở cả hai phía, cần tách trước khi quy nguyên nhân.
