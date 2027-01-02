# Nhận ra tên sketch còn nhiều dư địa

**Hậu kiểm có nhãn**, chỉ 23 / 18 lớp ánh xạ được, 13.105 / 11.064 sketch. Giữ ảnh trùng.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| P376 | 76,13 | 76,87 |
| Biết tên sketch | 97,38 | 98,93 |
| Biết tên photo | 86,89 | 79,28 |
| Chỉ xét tên lớp, giữ xác suất cũ | 74,30 | 76,18 |
| Chuẩn hóa lại | 85,73 | 79,20 |

Chuẩn hóa sketch nhân mọi điểm với cùng hằng số. Hiệu xếp hạng đến từ photo. Tỷ lệ trắng tăng từ 7,06 / 5,09 lên 16,47 / 18,31%. Dừng thu hẹp từ điển đơn thuần.

[Thiết kế](LABEL_PAIR_PROTOCOL.md) · [Mã f4ed4351](patchstudy/label_pair.py) · [Ext-1](patchstudy/label_pair_1.json) · [Ext-2](patchstudy/label_pair_2.json)
