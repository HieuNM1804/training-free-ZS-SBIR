# Tách head chọn và chấm không cải thiện xếp hạng

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| Max 49 patch | 66,06 | 63,74 |
| Max gồm FP | 67,23 | 64,20 |
| 11 head tự chấm | 67,30 | 64,23 |
| Head còn lại chấm | 63,86 | 63,46 |

**Dừng.** Δ so FP −5,30 / −1,23. Với [cặp sát điểm](TRANSFER_CONTROL_RESULTS.md), max 49 chọn đúng 63,76 / 60,15%, FP 51,92 / 49,82%. Hai photo chọn cùng một patch ở 11,62 / 13,97%. Không suy ra hiệu quả toàn gallery từ các cặp này.

[Thiết kế](HELDOUT_PROTOCOL.md) · [Mã hóa](patchstudy/heldout_encode.py) · [Chấm 34d7ae84](patchstudy/heldout_grade.py) · [Ext-1](patchstudy/heldout_grade_1.json) · [Ext-2](patchstudy/heldout_grade_2.json)
