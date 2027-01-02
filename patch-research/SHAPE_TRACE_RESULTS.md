# Patch tốt cho lớp lại kém nhận đúng ảnh nguồn

**Hậu kiểm.** Chọn patch theo AP lớp trên nửa `ext_`, đo trên nửa còn lại. Mỗi nguồn một phiếu. Đo AUC giữa ảnh nguồn và 99 ảnh khác cùng lớp.

| Chỉ số | Gần FP | Patch chọn bằng nhãn |
|---|---:|---:|
| AP lớp | 66,31 / 59,93 | 82,25 / 79,80 |
| AUC đúng nguồn | 59,59 / 61,14 | 57,81 / 59,47 |
| AUC bố cục | 67,44 / 67,18 | 64,84 / 64,36 |

Bố cục tráo vị trí đạt 50,35 / 50,42. Dừng dùng độ giống bố cục nguồn để nhận diện patch tốt. Chưa loại trừ đặc điểm hình dạng khác.

[Khóa](SHAPE_TRACE_PROTOCOL.md) · [Mã](patchstudy/shape_trace.py) · [Ext-1](patchstudy/shape_trace_1.json) · [Ext-2](patchstudy/shape_trace_2.json)
