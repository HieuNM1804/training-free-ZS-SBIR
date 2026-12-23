# Cùng photo ở vai trò âm và dương

[Đổi vai trò của cùng photo](radial_roles.md) và [kiểm tra precision khi ảnh đúng](radial_positive.md) cho thấy cả hai nhóm đều tăng.

Ext‑1 phát triển, `research/radial-patch-moment` trên `e04f01ef`, Tesla T4. [Kế hoạch](radial_roles-plan.md) · [GPU](../../../experiments/ext1_pair_replay/radial_roles.py) · [Dữ liệu](radial_roles.npz) · [Tái lập](../../../experiments/ext1_pair_replay/radial_roles_report.py) · [Kết quả](radial_roles.txt)

Dùng thứ tự chính thức, đo tỷ lệ một photo đứng trên các ảnh cùng lớp nó. Chia 24 lớp truy vấn khác lớp photo thành hai nửa. Ghép ảnh cùng lớp theo mức ưu tiên ban đầu ở 12 lớp, so bên giảm nhiều với bên còn lại trên 12 lớp kia và lớp đúng, rồi đổi vai hai nửa. Cân đều 25 lớp photo, 5.000 bootstrap seed 42 có điều kiện trên truy vấn. Mọi AP khớp [phép đếm cũ](radial_crossing.md).

Chênh mức giảm ưu tiên giữa hai phía là 11,488 [10,578, 12,402] điểm phần trăm khi truy vấn sai lớp và 1,620 [1,067, 2,222] khi đúng lớp. Hiệu hai con số dương ở 25/25 lớp. Có một thành phần giảm ưu tiên chung. Chưa thể suy ra tổn thất AP do chỉ so với ảnh cùng lớp photo.
