# So sánh đúng baseline của FP và P376

**Cả hai nhánh đều chưa tăng 5 điểm trên từng split.** Mọi hiệu tính trước làm tròn.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| FP bốn bản | 70,77 (+1,61) | 67,84 (+3,15) |
| P376 gốc | 76,44 | 75,32 |
| P376 bốn bản | 78,62 (+2,18) | 78,90 (+3,58) |
| P376 bốn bản thêm đọc chéo | 78,87 | 79,05 |

Riêng đọc chéo thêm 0,25 / 0,15 điểm, cả hai khoảng 95% chứa 0. Dừng cách đọc này. P376 đã dùng từ điển cố định nên mọi thay đổi dựa trên P376 phải đối chiếu với P376.

[Thiết kế](MATCHED_BASELINES_PROTOCOL.md) · [matched_grade](patchstudy/matched_grade.py) · [matched_encode](patchstudy/matched_encode.py) · [Ext-1](patchstudy/matched_grade_1.json) · [Ext-2](patchstudy/matched_grade_2.json) · [Tái lập và CI](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/e3d52dcc/patch-research/MATCHED_BASELINES_RESULTS.md)
