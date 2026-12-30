# P1090 | Chỉ sửa lớp thiếu tên nguyên vẹn có đủ không?

**Không đủ.** Hậu kiểm có nhãn từ P301, P1052, P1054 và V114. Quy ước thiếu tên là không có chỉ số tương ứng trong bộ từ đơn P301. Đối chiếu với hạng 0 trong P1054 trên toàn bộ sketch. Không dùng AP của mục gt của P301 khi w bằng −1. Giả định AP tăng lên 100 cho toàn bộ lớp thiếu và giữ nguyên P376 trên các lớp khác.

| Chỉ số | Ext‑1 | Ext‑2 |
|---|---:|---:|
| Sketch thiếu |1.074 / 14.179|1.630 / 12.694|
| AP P376 ở nhóm thiếu |90,62|71,94|
| Tỷ trọng tổng mất của P376 |3,02%|14,60%|
| Trần tăng trong giả định trên |+0,71|+3,60|
| mAP toàn tập tối đa trong giả định |77,15|78,93|

Không giới hạn cơ chế đổi cả lớp có tên. Nhóm thiếu chỉ gồm hai và ba lớp nên không thể suy ra tác động nhân quả của sự có mặt của tên. Tái lập bằng audit.py --v114 <V114/full1>. Xem summary.csv cho từng lớp.
