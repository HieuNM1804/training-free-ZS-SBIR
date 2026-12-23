# Tách độ nhạy theo miền ảnh và chiều truy hồi

22/12/2026 · [Kế hoạch](role_reverseplace-plan.md) · [B1 GPU 0](../../../experiments/ext1_pair_replay/role_breverse.py) · [Z GPU 1](../../../experiments/ext1_pair_replay/role_nreverse.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_reverseplace_report.py) · [Bảng đầy đủ](role_reverseplace.txt).

D đo phần lợi từ bản đồ vị trí chung của sketch trừ phần tương ứng của photo, cùng phép thay U bằng C như [thử nghiệm trước](role_nativeplace.md). Đảo chiều bằng chuyển vị cùng ma trận điểm. Tái lập tổng AP thuận từng lớp trong sai số 10⁻⁷. Cân đều 25 lớp, bootstrap ghép 5.000 lần seed 42. Các con số là chênh lệch độ nhạy, không phải mức tăng của phương pháp.

| Hệ | Chiều | D toàn bảng [CI95] | D ở 200 [CI95] |
|---|---|---:|---:|
| B1 | sketch → photo | 5,37 [2,90, 8,39] | 6,80 [3,80, 10,62] |
| B1 | photo → sketch | −0,75 [−2,79, 1,56] | −6,32 [−8,44, −4,48] |
| Z | sketch → photo | 3,73 [1,22, 6,35] | 6,00 [3,22, 9,22] |
| Z | photo → sketch | 3,27 [1,57, 4,91] | −2,30 [−3,33, −1,44] |

Cả hai hệ không qua tiêu chí gán độ nhạy lớn hơn cho miền sketch ở cả hai chỉ số. Ở đầu bảng, phía làm truy vấn nhạy hơn trên cả hai hệ. Trên toàn bảng chỉ Z có D dương rõ ở cả hai chiều. Nửa tổng D ở Z đạt 3,50 [1,81, 5,39] và nửa hiệu 0,23 [−0,95, 1,39]. Hiệu ứng ở B1 đi kèm vai trò encoder và kích thước gallery. Không suy diễn rằng làm phẳng attention của sketch sẽ cải thiện điểm, hoặc các vị trí đó nhất thiết thuộc nền. Chỉ dùng chiều thuận khi xét gain.
