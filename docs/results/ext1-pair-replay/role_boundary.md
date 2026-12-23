# Phần tương tác còn dự báo ở biên của z

18/12/2026 · [Thiết kế](role_boundary-plan.md) · [Đặc trưng và phép đo](../../../experiments/ext1_pair_replay/role_boundary.py) · [Bảng](role_boundary.txt) · [Tổng theo lớp](role_boundary.npz)

Mỗi photo đúng có hai ảnh sai gần nhất kẹp trên và dưới theo thứ tự của điểm nền. Tỷ lệ thắng phía trên trừ tỷ lệ thua phía dưới có đối chứng là 0 khi dùng chính điểm nền. Bỏ các trường hợp không đủ hai phía hoặc bằng điểm với ảnh đúng khỏi chẩn đoán. Giữ nguyên mọi ảnh khi xếp hạng. Với q là CLS sketch, R là đáp ứng của 49 patch, lấy d = normalize((I−qqᵀ)RᵀRq). N dùng attention gốc, U chia đều khối lượng 49 patch của từng head.

| Biên | Đầu đọc | Thắng bên sai | Hỏng bên đúng | Chênh và CI95 theo lớp |
|---|---|---:|---:|---:|
| Cosine | N |88,83|11,18|+77,65 [72,63, 82,26]|
| Cosine | U |89,53|10,48|+79,05 [74,01, 83,63]|
| z | Cosine |49,80|48,84|+0,95 [−11,19, 13,16]|
| z | N |59,23|37,63|+21,60 [10,43, 32,98]|
| z | U |56,80|40,35|+16,45 [4,95, 28,35]|

Ở biên z, 5.795.230 trên 9.710.045 vị trí dương thỏa điều kiện, chiếm 99,97% tổng mất AP cộng theo vị trí dương, tính trên cả 14.179 truy vấn. Vượt nội suy tuyến tính 61,70% với N. Ở biên cosine là 89,82%. N hơn U qua CI chỉ ở biên z. Không khẳng định attention gốc luôn tốt hơn chia đều. Điểm nền ở đây dùng sắp xếp ổn định phục vụ chẩn đoán. Độ lệch AP của z so evaluator chính dưới 0,0001 điểm. [Thử thay biểu diễn](role_tangent.md).
