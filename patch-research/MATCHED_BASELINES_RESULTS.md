# So sánh đúng baseline của FP và P376

**Bốn bản của cùng một sketch** gồm gốc, lật ngang, tô xám và tô xám rồi lật. [Chỉ tô pixel trắng](patchstudy/matched_encode.py) theo [độ bao quanh](patchstudy/fp_fill_check.py). Giữ nguyên photo, lấy trung bình bốn điểm. Mọi hiệu tính trước làm tròn.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| FP gốc và tô | 70,35 | 67,35 |
| FP bốn bản | 70,77 (+1,61) | 67,84 (+3,15) |
| P376 gốc | 76,44 | 75,32 |
| P376 gốc và tô | 77,86 | 78,10 |
| P376 bốn bản | 78,62 (+2,18) | 78,90 (+3,58) |
| P376 bốn bản thêm đọc chéo | 78,87 | 79,05 |

Đọc chéo thêm 0,25 / 0,15. Cả hai khoảng 95% chứa 0.

[Thiết kế](MATCHED_BASELINES_PROTOCOL.md) · [matched_grade](patchstudy/matched_grade.py) · [matched_encode](patchstudy/matched_encode.py) · [Ext-1](patchstudy/matched_grade_1.json) · [Ext-2](patchstudy/matched_grade_2.json) · [Tái lập và CI](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/e3d52dcc/patch-research/MATCHED_BASELINES_RESULTS.md)
