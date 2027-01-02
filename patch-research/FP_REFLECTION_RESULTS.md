# Patch tốt có đi theo nét khi lật ngang?

**Dừng chọn theo độ ổn định.** Phần dư giống nhau nhất chỉ chọn ô có nét trên 1,35% / 0,93% sketch.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| FP hai hướng | 69,77 | 65,39 |
| Patch gần FP ở hai hướng | 67,98 | 64,25 |
| Phần dư giống nhất | 4,91 | 7,11 |

Khi **biết AP** để chọn patch ở một hướng rồi theo nét sang hướng kia, đạt 75,40 / 73,04. Giữ cùng tọa độ chỉ đạt 46,48 / 47,61. Vị trí có giá trị lặp lại nhưng chưa biết chọn đúng khi thiếu nhãn.

[Thiết kế](FP_REFLECTION_PROTOCOL.md) · [fp_reflection](patchstudy/fp_reflection.py) · [fp_reflect_encode](patchstudy/fp_reflect_encode.py) · [Ext-1](patchstudy/fp_reflection_1.json) · [Ext-2](patchstudy/fp_reflection_2.json) · [Tái lập và CI](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/39d223f4/patch-research/FP_REFLECTION_RESULTS.md)
