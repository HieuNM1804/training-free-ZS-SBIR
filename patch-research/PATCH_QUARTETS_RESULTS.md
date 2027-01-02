# Ghép đúng hai patch chưa cho biết nên lấy cặp nào

Trong bốn patch gần FP, loại hòa AP hạng 2–3 còn 14.179 / 11.044 sketch.

| Tỷ lệ (%) | Ext-1 | Ext-2 |
|---|---:|---:|
| Ghép hai patch tốt cùng phía | 49,55 | 48,69 |
| Ghép theo vị trí | 38,22 | 38,64 |
| Chọn đúng phía theo độ giống nhau, toàn tập | 48,30 | 48,49 |

**Dừng bộ chọn.** mAP 65,99 / 62,41 so FP 69,16 / 64,69. Biết phía tốt đạt 72,80 / 70,75. Nếu cho giữ FP, cận 74,25 / 72,40. Phải kiểm tra lợi thế ghép có đến từ hình học chung.

[Thiết kế](PATCH_QUARTETS_PROTOCOL.md) · [Mã 42131dde](patchstudy/patch_quartets.py) · [Ext-1](patchstudy/patch_quartets_1.json) · [Ext-2](patchstudy/patch_quartets_2.json)
