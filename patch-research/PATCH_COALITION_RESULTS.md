# Đổi trọng số của patch dẫn đầu

**Dừng.** Cận biết nhãn tăng 3,58 / 5,01. Riêng Ext-1 đã loại mục tiêu +5 cho cách đổi này.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| 47 patch bỏ phiếu | 66,70 | 62,83 |
| Tráo phiếu | 65,66 | 62,05 |
| Hai đầu mút | 68,26 | 64,12 |
| Tốt nhất có nhãn, kể cả giữ FP | 72,74 | 69,70 |

Bỏ phiếu hơn tráo +1,04 / +0,78 nhưng giảm 2,46 / 1,86 so FP. Lần đầu lệch số học do cache. Đã xác minh lại đúng FP gốc.

[Thiết kế](PATCH_COALITION_PROTOCOL.md) · [Mã hóa](patchstudy/coalition_encode.py) · [Chấm 91b4c623](patchstudy/coalition_grade.py) · [Ext-1](patchstudy/coalition_grade_1.json) · [Ext-2](patchstudy/coalition_grade_2.json)
