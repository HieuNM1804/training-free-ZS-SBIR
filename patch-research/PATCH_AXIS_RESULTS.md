# Đoán đúng dấu không đảm bảo AP cao

**Hậu kiểm** trên `ext_`. G đúng dấu ở 69,41 / 65,16% lượt trên 49 trục. Q ảnh chỉ đạt 22,59 / 23,99%, nên cần kiểm tra cả đảo dấu Q.

| AP cùng nửa | Ext-1 | Ext-2 |
|---|---:|---:|
| FP | 68,38 | 60,64 |
| G trên trục gần FP | 64,67 | 57,39 |
| G trên trục tốt ở nửa kia | 68,42 | 63,30 |
| Biết thêm dấu tốt ở nửa đích | 84,39 | 85,01 |

Dù biết trục tốt ở nửa khác, chọn dấu bằng G chỉ hơn FP +0,04 / +2,66. Dừng bộ chọn này.

[Khóa](PATCH_AXIS_PROTOCOL.md) · [Mã](patchstudy/patch_axis.py) · [Ext-1](patchstudy/patch_axis_1.json) · [Ext-2](patchstudy/patch_axis_2.json)
