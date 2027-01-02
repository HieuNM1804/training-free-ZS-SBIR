# Hiệu chỉnh cực đại bằng patch phản chiếu

**Dừng.** So FP gốc, X tăng 0,19 / 1,29 điểm. So FP hai hướng, X đổi −0,42 / +0,60. Cả hai CI 95% chứa 0.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| FP hai hướng | 69,77 | 65,39 |
| M · patch thật | 68,56 | 65,14 |
| R · phản chiếu | 69,54 | 65,42 |
| (M + R)/2 | 70,28 | 66,48 |
| X · FP + M − R | 69,35 | 65,99 |

Phần vượt FP của M dự báo đúng 61,35% / 59,57% cặp sát hạng trong top 200. Dùng M trực tiếp vẫn thua FP hai hướng.

[Thiết kế](FP_MIRROR_MAX_PROTOCOL.md) · [Mã 902cafdd](patchstudy/fp_mirror_max.py) · [Ext-1](patchstudy/fp_mirror_max_1.json) · [Ext-2](patchstudy/fp_mirror_max_2.json)
