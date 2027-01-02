# Patch ít bổ sung lớp mới khi số đề cử ngang nhau

**Hậu kiểm có nhãn**. Khi Q trượt hai vị trí đầu, có 4.179 / 4.476 lượt qua hai chiều. Tỷ lệ có lớp đúng trong cùng số đề cử ở patch là 76,84 / 71,96%, ở FP 89,57 / 88,49%. Chỉ patch có 2,39 / 1,52%.

| mAP trên nửa còn lại | Ext-1 | Ext-2 |
|---|---:|---:|
| FP | 69,21 | 63,31 |
| Biết lớp để chọn patch | 78,51 | 74,97 |
| So lớp đúng với đối thủ | 75,77 | 69,54 |
| So hai lớp dự đoán | 68,92 | 61,25 |

Dừng chọn theo cặp. Đối thủ làm giảm 2,74 / 5,44 so với chỉ biết lớp.

[Khóa](PATCH_RIVALS_PROTOCOL.md) · [Mã](patchstudy/patch_rivals.py) · [Ext-1](patchstudy/patch_rivals_1.json) · [Ext-2](patchstudy/patch_rivals_2.json)
