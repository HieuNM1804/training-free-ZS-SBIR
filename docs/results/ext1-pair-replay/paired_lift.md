# Trên ô trắng, dấu đã đổi ở bước đọc tuyến tính

[Lớp gây nhầm](paired_rivals.md) · [Theo block](paired_stage.md) · [Ô trắng](paired_depth.md) · [Ghép lớp sai](paired_prior.md) · [Tách phép đọc](paired_lift.md) · [Bỏ ô trắng](white_effect.md)

Sketchy Ext‑1 phát triển, `research/weight-moment-null` tại `e04f01ef`, Tesla T4. [Kế hoạch](paired_lift-plan.md) · [GPU](../../../experiments/ext1_pair_replay/paired_lift.py) · [Dữ liệu](paired_lift.npz) · [Tái lập](../../../experiments/ext1_pair_replay/paired_lift_report.py) · [Kết quả](paired_lift.txt)

Giữ nguyên 35.762 cặp vẽ cùng nguồn có ô trắng và ô biến thiên tại các tọa độ chung. Đo mức đồng biến giữa thay đổi hạng 24 lớp sai theo từng đầu đọc và thay đổi tỷ trọng tổn thất R. Đầu đọc U khớp đúng từng thứ hạng và dự đoán của [phép đo trước](paired_depth.md). Không gán đơn vị mAP cho chỉ số này.

| Biểu diễn trên ô trắng | Mọi cặp đủ điều kiện | 8.730 cặp khớp AP trong 2,5 điểm |
|---|---:|---:|
| U, trung bình hướng value | −0,571 | −0,256 |
| A, trung bình hướng sau attention | +0,029 | +0,015 |
| L, tổng vector đã nhân attention | +0,297 | +0,107 |
| T, moment trước căn | +1,112 | +0,420 |
| R, moment sau căn có dấu | +1,427 | +0,585 |

L có khoảng 95% [0,130, 0,468] ở toàn tập và [−0,010, 0,217] khi khớp AP. Cả hai đều trượt yêu cầu L âm. Không quy sự đảo dấu cho tích ngoài. Tỷ lệ chọn đúng lớp từ R ở ô trắng là 13,96% so với 81,47% ở ô biến thiên. Các phép đo chỉ dùng tâm lớp sau trích xuất. Qua L sang T còn đổi cách biểu diễn photo. Không thể suy từ đây rằng ô trắng làm giảm AP. Cân đều nguồn, 5.000 bootstrap 25 lớp seed 42.
