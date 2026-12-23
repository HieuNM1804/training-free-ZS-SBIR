# Ô trắng giống hệt đi ngược thứ tự lớp gây nhầm ở cuối block 11

Sketchy Ext‑1 phát triển, `research/weight-moment-null` trên `e04f01ef`, Tesla T4. [Kế hoạch](paired_depth-plan.md) · [GPU](../../../experiments/ext1_pair_replay/paired_depth.py) · [CPU](../../../experiments/ext1_pair_replay/paired_depth_report.py) · [Số liệu](paired_depth.txt) · [Dữ liệu](paired_depth.npz)

Trong 35.852 cặp cùng nguồn, 35.762 có cả hai nhóm ở cùng tọa độ. Dùng patch trắng 255 mọi kênh và patch có biến thiên ở cả hai ảnh. Mỗi nguồn cân đều. Dùng tâm photo của 25 lớp để đo, không thay đổi đặc trưng truy hồi. Phân vị 24 lớp âm ở hai ô trắng giống nhau tại đầu vào.

| Tỷ trọng lỗi | Ô trắng block 11 | Khoảng 95% | Ô có biến thiên |
|---|---:|---:|---:|
| R | −0,571 | −0,782 đến −0,384 | 5,474 |
| B1 | −0,218 | −0,335 đến −0,101 | 4,085 |
| W0 | −0,335 | −0,455 đến −0,216 | 4,491 |

Chỉ số là [đồng biến theo lớp âm](paired_stage.md), không phải mAP. Tỷ lệ chọn đúng lớp cuối ở ô trắng 2,22% và ô có biến thiên 78,75%. Giới hạn chênh AP ở 2,5 điểm cho 8.730 cặp, hệ số trắng của R còn −0,256 [−0,377, −0,138], B1 và W0 có khoảng chứa 0. Không đạt giả thuyết ban đầu. Bootstrap ghép 25 lớp, 5.000 lượt seed 42. Không kết luận ô trắng làm giảm mAP.
