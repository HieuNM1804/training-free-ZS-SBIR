# Để photo chọn giữa hai patch

**Dừng.** So P376 bốn bản, ΔmAP +0,14 [−0,10, +0,38] / −0,07 [−0,41, +0,20]. Không đạt mục tiêu.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| P376 bốn bản | 78,62 | 78,90 |
| Photo chọn | 78,76 | 78,83 |
| Sketch chọn | 78,90 | 78,45 |
| Tráo patch | 77,06 | 77,44 |
| Chọn ngược | 70,87 | 72,51 |

Ở cặp đúng sai liền hạng sát điểm, phần điều chỉnh nghiêng về ảnh đúng 58,39% / 53,67% sau cân bằng. Khoảng 95% của Ext-2 chứa 50%.

[Thiết kế](PATCH_CONDITIONING_PROTOCOL.md) · [Mã fb7dab58](patchstudy/patch_conditioning.py) · [Ext-1](patchstudy/patch_conditioning_1.json) · [Ext-2](patchstudy/patch_conditioning_2.json)
