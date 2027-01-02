# Chưa thấy attention xếp patch kém riêng trên sketch

Hậu kiểm trên `ext_`, mỗi nguồn một phiếu. Tỷ lệ attention ưu tiên patch có AP cao hơn, bỏ cặp hòa.

| Sketch / photo (%) | Ext-1 | Ext-2 |
|---|---:|---:|
| Query FP, 49 patch | 60,67 / 62,61 | 65,03 / 63,14 |
| Query gốc, 49 patch | 56,56 / 58,75 | 59,44 / 59,65 |
| Query FP, 12 gần FP | 59,98 / 56,60 | 58,13 / 60,01 |

Toàn gallery, FP 69,16 / 64,69. Đổi riêng Query sang CLS cuối 66,66 / 62,16. Chia đều 47,43 / 42,19. Hai split khác cutoff.

[Thiết kế](PAIRED_ROUTING_PROTOCOL.md) · [Mã hóa](patchstudy/routing_encode.py) · [Chấm d4301297](patchstudy/routing_grade.py) · [Ext-1](patchstudy/routing_grade_1.json) · [Ext-2](patchstudy/routing_grade_2.json)
