# Loại phép chiếu lên phần bù của moment từ trọng số

[Kiểm tra hướng từ checkpoint](radial_axis.md) · [MVP đã loại](weight_null.md) · [Trần của hai bảng xếp hạng](weight_cross.md)

Sketchy Ext‑1 phát triển, `research/weight-moment-null` trên `e04f01ef`, Kaggle Tesla T4. [Kế hoạch](weight_null-plan.md) · [Cơ sở](radial_axis.md) · [GPU](../../../experiments/ext1_pair_replay/weight_null.py) · [Dữ liệu](weight_null.npz) · [CPU](../../../experiments/ext1_pair_replay/weight_null_report.py) · [Kết quả](weight_null.txt)

| Đầu đọc | mAP | P@100 | Chọn nguồn (%) |
|---|---:|---:|---:|
| R gốc | 72,526 | 78,078 | 62,376 |
| M hai phía | 72,605 | 78,196 | 62,335 |
| I hai phía | 72,518 | 78,098 | 62,349 |
| M chỉ ở sketch | 72,612 | 78,206 | 62,327 |

R gốc tái lập đúng từng truy vấn. M tăng 0,080 [−0,076, 0,220] mAP so R, thua 0,041 [0,016, 0,065] điểm phần trăm chọn nguồn. M so với chỉ chiếu sketch −0,006 mAP. Chiếu cả hai phía chủ yếu thay đổi chuẩn của photo so với chỉ chiếu sketch, vì phép chiếu đối xứng và lũy đẳng. Không đạt yêu cầu tăng thêm 2 điểm so R. Loại, không chỉnh cường độ hay thử chọn hướng khác. 5.000 bootstrap 25 lớp ghép seed 42, gallery đầy đủ, giữ mọi ảnh trùng.
