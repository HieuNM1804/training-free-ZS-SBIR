# Loại trục lấy từ 49 vị trí không có nội dung

19/12/2026 · `research/positional-null-quotient`, nền `4922e206` · ViT‑B/32, Tesla T4. [Thiết kế](role_posnull-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_posnull.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_posnull_report.py) · [Kết quả](role_posnull.txt) · [Phép ghép](role_pairrecover.md).

Tín hiệu u chỉ dùng CLS và positional embedding từ checkpoint qua 11 block rồi tính R. Tích vô hướng sau chiếu bằng tích gốc trừ tích hai tọa độ trên u. Kiểm tra trực tiếp trên vector. Chấm 14.179 sketch độc lập, 17.100 photo, giữ trùng, cùng tham số với R. Bootstrap ghép 25 lớp, 5.000 lần seed 42.

| Chỉ số | R | Chiếu vuông góc | Chênh [95%] |
|---|---:|---:|---:|
| mAP |72,52570|72,52388|−0,00183 [−0,00972, 0,00605]|
| mAP@200 |78,55896|78,56054|+0,00159 [−0,00367, 0,00687]|
| Thắng ảnh nguồn (%) |62,37565|62,37099|−0,00466 [−0,01179, 0,00233]|

Chiếu lên u chỉ đạt trung bình 0,01936 với sketch và 0,01882 với photo. Theo từng lớp giữ ngoài, tương quan giữa tọa độ photo và ưu tiên trung bình từ 24 lớp còn lại nằm từ −0,178 đến −0,071. Thống kê này chỉ đo sau khi chấm. Hướng dự báo sai dấu và có tác động gần 0. Dừng theo ngưỡng. Chưa thể bác bỏ ảnh hưởng của tương tác giữa vị trí và nội dung trong mạng.
