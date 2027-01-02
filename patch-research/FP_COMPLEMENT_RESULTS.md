# Patch còn hữu ích ở sketch khó không?

**Patch còn thông tin, chọn theo độ gần FP khai thác được rất ít.** Nhóm khó có AP dưới 50 ở cả FP và P376, với cả ảnh gốc và bốn bản.

| Trong nhóm khó | Ext-1 | Ext-2 |
|---|---:|---:|
| Sketch | 2.043 | 1.864 |
| Có patch đạt 50 AP | 802 | 1.048 |
| Patch gần FP đạt 50 AP | 93 | 126 |
| Không patch nào đạt 50 AP | 1.241 | 816 |

Trên toàn tập, chọn gần FP đạt 66,96 / 63,29 so với FP 69,16 / 64,69. Mốc 83,27 / 86,00 cần nhãn để chọn giữa FP và 49 patch. Nhóm khó chiếm 54,1% / 61,7% phần mAP còn mất của P376 bốn bản.

[Thiết kế](FP_COMPLEMENT_PROTOCOL.md) · [fp_complement](patchstudy/fp_complement.py) · [Ext-1](patchstudy/fp_complement_1.json) · [Ext-2](patchstudy/fp_complement_2.json) · [Tái lập và CI](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/2b0541ae/patch-research/FP_COMPLEMENT_RESULTS.md)
