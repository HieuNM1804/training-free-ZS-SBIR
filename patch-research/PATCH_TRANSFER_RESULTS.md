# Cùng patch qua hai nửa ảnh đích

Hậu kiểm **có nhãn** trên `ext_`, 2.500 / 2.100 nguồn. Mỗi ô là AP trung bình @all / @200 theo split. Đọc sketch và photo nguồn như hai truy vấn độc lập.

| Truy vấn | Sketch | Photo |
|---|---:|---:|
| FP | 68,38 / 60,64 | 87,69 / 85,94 |
| Giữ patch tốt nhất nửa kia | 82,25 / 79,80 | 93,13 / 93,10 |
| Chuyển patch từ ảnh cặp | 77,08 / 71,93 | 86,24 / 83,40 |
| Đổi nguồn cùng lớp | 77,00 / 71,68 | 86,45 / 83,03 |

Patch tốt nhất vẫn thuộc top 3 kể cả hòa ở 97,84 / 91,10% sketch. Chưa thấy lợi thế ổn định của đúng nguồn trên toàn mẫu.

[Thiết kế](PATCH_TRANSFER_PROTOCOL.md) · [Chấm 33928a57](patchstudy/patch_transfer.py) · [Ext-1](patchstudy/patch_transfer_1.json) · [Ext-2](patchstudy/patch_transfer_2.json)
