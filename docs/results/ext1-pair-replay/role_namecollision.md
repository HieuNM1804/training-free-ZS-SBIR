# Một tên thắng có che mất thông tin lớp?

22/12/2026 · `research/causal-name-state` trên 4922e206 · [Thiết kế](role_namecollision-plan.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_bcollide.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_ncollide.py) · [Tái lập](../../../experiments/ext1_pair_replay/role_namecollision_report.py) · [Bảng](role_namecollision.txt) · [Đối chứng bản vẽ mới](role_freshname-plan.md) · [Mã B1](../../../experiments/ext1_pair_replay/role_bfresh.py) · [Mã Z](../../../experiments/ext1_pair_replay/role_nfresh.py) · [Xác minh](../../../experiments/ext1_pair_replay/role_freshname_report.py) · [Bảng](role_freshname.txt).

Giữ q, lấy hai bản đối chứng cùng tên dẫn đầu với q. Một bản cùng lớp khác nguồn, một bản khác lớp. S là bản đã chọn, F là bản khác cùng nguồn, P là photo cùng nguồn. Tính tỷ lệ xếp đúng hai ứng viên, mỗi q trọng số như nhau. Số sau là % thắng cặp, không phải mAP.

| Hệ | Đặc trưng | S | F | P | P−F [CI95] |
|---|---|---:|---:|---:|---:|
| B1 | CLS |78,10|82,65|72,39|−10,26 [−16,34, −4,65]|
| B1 | Phân bố từ |78,67|80,85|86,62|+5,77 [3,27, 8,23]|
| Z | CLS |76,62|81,41|71,80|−9,61 [−16,99, −2,38]|
| Z | Phân bố từ |76,54|80,88|87,31|+6,43 [3,60, 9,02]|

Chênh kép giữa hai cách đọc tăng 16,03 [10,41, 22,37] và 16,04 [9,77, 22,97]. Cân theo q, bootstrap ghép 25 lớp, 5.000 lần seed 42. 11.213 và 8.986 truy vấn đủ đối chứng, lần lượt chiếm 84,44% và 64,93% tổng mất AP. Đây là phần mất của các truy vấn đủ điều kiện, không phải tổn thất do trùng tên. Phân bố từ dùng cosine. Với B1, photo dùng softmax CLIP thay vì đầu đọc gốc. Với Z, cosine khác tích vô hướng của baseline. Tên của F và P không bị ép giống tên ban đầu. Một phép hoán vị trong nguồn. Cần kiểm tra trên cùng tập truy vấn và tỷ lệ thắng không hàm ý mAP.
