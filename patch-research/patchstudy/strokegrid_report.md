# Theo nét qua ranh giới patch trên Sketchy

Dừng theo [tiêu chí đã chốt](strokegrid_plan.md). Độ ổn định của hướng dư nhận ra vùng nét qua ba lần dịch 16 pixel, nhưng thua cosine với FP khi phân biệt patch có AP cao hơn FP. Không tối ưu bộ chọn, chưa đánh giá TU-Berlin.

## AUC trong từng sketch

Mỗi sketch có ít nhất một patch thắng FP và một patch còn lại trong nhóm có đối chứng. Xác suất xếp patch thắng lên trên được tính trên mọi cặp trong sketch rồi lấy trung bình đều giữa các sketch. Hòa tính nửa điểm. Nhãn chỉ dùng hậu kiểm.

|Split|Sketch đủ điều kiện / tổng|Patch có đối chứng|Đúng nét|Sai nét|Cosine FP|
|---|---:|---:|---:|---:|---:|
|Ext-1|11023 / 14179|100436|0.4707|0.4521|0.6570|
|Ext-2|9217 / 12694|88662|0.4716|0.4818|0.6107|

## Chênh lệch và khoảng tin cậy 95%

Bootstrap ghép cặp theo lớp 10.000 lần, seed 42. Hàng cuối đo chênh lệch độ tương đồng hướng dư, khác thang AUC.

|Phép đo|Ext-1|Ext-2|
|---|---:|---:|
|AUC đúng trừ cosine|-0.1863 [-0.2329, -0.1430]|-0.1391 [-0.1781, -0.0988]|
|AUC đúng trừ sai|+0.0186 [-0.0113, +0.0486]|-0.0102 [-0.0311, +0.0093]|
|Độ tương đồng đúng trừ sai|+0.4460 [+0.4249, +0.4678]|+0.4384 [+0.4048, +0.4709]|

## Kiểm tra độ nhạy và tái lập

- [Ext-1](strokegrid_metrics_1.json) có 13016 sketch nếu bỏ điều kiện có đối chứng sai. AUC đúng 0.4757, cosine 0.6703. FP 69.159, trung bình FP bốn bản 70.506.
- [Ext-2](strokegrid_metrics_2.json) có 10736 sketch nếu bỏ điều kiện có đối chứng sai. AUC đúng 0.4784, cosine 0.6182. FP 64.691, trung bình FP bốn bản 66.202.

Ext-1 dùng mAP toàn gallery, Ext-2 dùng mAP@200. Sai lệch tối đa dưới 0,0002 điểm khi đối chiếu mẫu với bộ chấm KD-SBIR. Điểm trung bình bốn bản là mốc đối chiếu.

[Mã đo](strokegrid_geom.py) · [Chấm gallery](strokegrid.py) · [Thống kê](strokegrid_stats.py) · [Kiểm thử](test_strokegrid.py)
