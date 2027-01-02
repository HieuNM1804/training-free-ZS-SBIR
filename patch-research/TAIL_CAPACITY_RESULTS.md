# Một từ có thể mang đủ tín hiệu, nhưng chọn bằng FP còn yếu

**Chẩn đoán dùng nhãn**. Chọn theo AP trên nửa kia của gallery, bỏ tên thật trong nhóm xét. Hai chiều lấy trung bình. Không so trực tiếp với toàn gallery.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| P376 cùng nửa | 76,47 | 74,68 |
| Xếp lại 33–512 | 79,92 | 80,24 |
| Đổi với hạng 1 | 81,59 | 82,35 |
| Dồn vào từ tốt nhất | 90,05 | 89,17 |
| Chỉ dùng từ tốt nhất | 92,17 | 86,76 |
| Chỉ dùng từ FP chọn | 46,33 | 40,23 |

Dồn 19,04 / 19,54% xác suất tăng 13,58 [11,03, 16,54] / 14,49 [10,26, 19,62]. Cần kiểm tra bộ chọn độc lập.

[Khóa](TAIL_CAPACITY_PROTOCOL.md) · [Mã c801ac46](patchstudy/tail_capacity.py) · [Ext-1](patchstudy/tail_capacity_1.json) · [Ext-2](patchstudy/tail_capacity_2.json)
