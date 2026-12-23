# Tín hiệu về lớp âm đã hiện diện sau block 9

Ext‑1 phát triển, `research/weight-moment-null` tại `e04f01ef`, CPU trên dữ liệu T4. [Kế hoạch](paired_stage-plan.md) · [Mã](../../../experiments/ext1_pair_replay/paired_stage_report.py) · [Số liệu](paired_stage.txt) · [Lớp gây nhầm](paired_rivals.md)

Ở mỗi giai đoạn, sắp 24 lớp sai theo đáp ứng trung bình của patch có nét với tâm photo. So độ thay đổi thứ tự lớp sai với độ thay đổi tỷ trọng lỗi của từng lớp giữa hai bản vẽ cùng nguồn. Thước đo là tích vô hướng của hai chênh lệch, nhân 50. Đây là chỉ số chẩn đoán, không có đơn vị mAP. Chỉ các phép đo hậu nghiệm sử dụng nhãn và tâm photo.

| Hệ | Block 9 | Attention 10 | MLP10 | Attention 11 | MLP11 |
|---|---:|---:|---:|---:|---:|
| R | 4,121 | 4,435 | 5,012 | 5,126 | 5,473 |
| B1 | 3,078 | 3,213 | 3,805 | 3,903 | 4,083 |
| W0 | 3,389 | 3,497 | 4,149 | 4,260 | 4,504 |

Trên 8.749 cặp lệch tối đa 2,5 điểm AP ở từng hệ, chênh cuối trừ đầu còn dương ở cả R, B1, W0. Tổng mức tăng qua MLP trừ qua attention lần lượt −0,357 [−0,844, 0,136], −0,004 [−0,301, 0,287] và +0,037 [−0,254, 0,312]. Bác bỏ lập luận tăng chủ yếu qua MLP theo ngưỡng đã chốt. Không xác định nguyên nhân từ tương quan. Cân đều nguồn, 5.000 bootstrap lớp, seed 42.
