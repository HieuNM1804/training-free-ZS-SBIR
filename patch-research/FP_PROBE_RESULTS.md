# Tín hiệu giúp chọn patch nằm ở đâu?

**Dừng chọn bằng bản tô.** Trên toàn gallery, giảm 1,67 / 0,47 điểm so FP gốc.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| FP gốc và tô | 70,35 | 67,35 |
| Bản gốc chọn patch | 66,96 | 63,29 |
| Bản lật chọn | 66,92 | 63,34 |
| Bản tô chọn | 67,49 | 64,22 |

**Chẩn đoán có nhãn**, chỉ chấm ảnh `ext_`. FP đạt 68,06 / 61,97. Ảnh nguồn chọn patch đạt 75,57 / 72,46. Một ảnh khác đúng lớp đạt 75,36 / 71,74, kỳ vọng trên 99 lựa chọn. Chưa có cách suy ra lớp đúng.

[Thiết kế](FP_PROBE_PROTOCOL.md) · [Mã 6d32368c](patchstudy/fp_probe.py) · [Ext-1](patchstudy/fp_probe_1.json) · [Ext-2](patchstudy/fp_probe_2.json)
