# Bỏ trực tiếp ô trắng ở đầu đọc không đủ sửa lỗi

Sketchy Ext‑1 phát triển · `research/weight-moment-null` trên `e04f01ef` · Tesla T4. [Kế hoạch](white_effect-plan.md) · [GPU](../../../experiments/ext1_pair_replay/white_effect.py) · [Dữ liệu](white_effect.npz) · [CPU](../../../experiments/ext1_pair_replay/white_effect_report.py) · [Số liệu](white_effect.txt)

Giữ toàn bộ ảnh, attention và các lớp bên trong. Tại phép gộp cuối của sketch, đặt về 0 đóng góp trực tiếp của các patch 32 × 32 có mọi kênh bằng 255. Gallery giữ nguyên 17.100 ảnh. So sánh ghép trên 25 lớp, 5.000 bootstrap seed 42. Nhóm khó là các sketch mà cả năm trạng thái trong [phép đo trước](redraw_peak.md) chọn sai lớp.

| Nhóm | R | Bỏ ô trắng | Hiệu và khoảng 95% | Trần tăng khi chọn vị trí từng ảnh sai |
|---|---:|---:|---:|---:|
| 14.179 sketch | 72,526 | 72,786 | +0,261 [−0,083, 0,601] | +0,898 [0,671, 1,164] |
| 2.032 sketch khó | 22,800 | 23,215 | +0,415 [−0,067, 0,858] | +1,377 [1,131, 1,657] |

Điểm tăng từ các thay đổi có lợi là 0,877, bị bù trừ bởi 0,617 điểm mất. Chỉ 16/25 lớp tăng. [Trần có dùng nhãn](weight_cross.md) cho phép từng ảnh sai chọn số ảnh đúng đứng trước lớn hơn trong hai bảng xếp hạng. Cận trên 95% toàn tập thấp hơn 2 điểm nên loại hướng chọn giữa hai đầu đọc này. Đây là chẩn đoán. Chưa loại trừ ảnh hưởng gián tiếp qua attention. Không dùng trần để truy hồi.
