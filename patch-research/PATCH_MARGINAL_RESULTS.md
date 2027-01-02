# Bỏ một patch ở đầu đọc FP

**Dừng.** Dùng nhãn chọn tối ưu một lần bỏ hoặc giữ FP vẫn chỉ tăng 2,97 / 4,00 mAP.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| Bỏ patch nhận nhiều attention nhất | 66,58 | 62,89 |
| Bỏ patch nhận ít nhất | 69,17 | 64,70 |
| Cận biết nhãn | 72,13 | 68,69 |

Trong 12 patch gần FP, thứ tự đóng góp khớp AP riêng 77,11 / 77,40%, khớp attention 53,32 / 54,77%. Loại hòa từng phép. AP riêng và đóng góp đều dùng nhãn cùng gallery, chưa suy ra cách chọn khi truy vấn.

[Thiết kế](PATCH_MARGINAL_PROTOCOL.md) · [Mã hóa](patchstudy/marginal_encode.py) · [Chấm 0f88ae24](patchstudy/marginal_grade.py) · [Ext-1](patchstudy/marginal_grade_1.json) · [Ext-2](patchstudy/marginal_grade_2.json)
