# Chọn patch ở một hướng, chấm ở hướng kia

**Dừng.** Chấm chéo giảm 3,36 / 1,20 điểm so FP gốc và giảm 2,76 / 1,66 so chọn và chấm cùng hướng.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| FP hai hướng | 69,77 | 65,39 |
| Cùng hướng | 68,56 | 65,14 |
| Chọn chung | 68,34 | 64,75 |
| Chấm chéo | 65,80 | 63,49 |

Trong cặp patch gần FP tương đương, photo khác cùng lớp chọn đúng patch tốt hơn ở 62,24% / 60,32% trường hợp. Trên hai photo đúng sai liền hạng, ảnh sai chỉ bị phạt nhiều hơn trong 49,75% / 48,72% trường hợp sau cân bằng.

[Thiết kế](FP_CROSS_CHECK_PROTOCOL.md) · [fp_cross_check](patchstudy/fp_cross_check.py) · [Ext-1](patchstudy/fp_cross_check_1.json) · [Ext-2](patchstudy/fp_cross_check_2.json) · [Tái lập và CI](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/9f7e083e/patch-research/FP_CROSS_CHECK_RESULTS.md)
