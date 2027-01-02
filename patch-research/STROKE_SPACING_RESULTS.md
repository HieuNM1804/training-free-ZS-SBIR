# Giãn đúng khe không tăng mAP

**Dừng.** Xác suất tách hai biên theo mô hình lưới ngẫu nhiên tăng 2,48 / 2,62 điểm phần trăm trên các khe. Ghép đều điểm trước và sau giãn vẫn thua cả đối chứng đảo vị trí.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP bốn bản | 70,77 | 67,84 |
| Thêm giãn khe | 69,57 | 66,29 |
| Thêm bản đảo | 69,65 | 66,70 |
| P376 bốn bản | 78,62 | 78,90 |
| Thêm giãn khe | 78,14 | 78,70 |
| Thêm bản đảo | 78,21 | 78,75 |

[Thiết kế](STROKE_SPACING_PROTOCOL.md) · [Xử lý ảnh](patchstudy/stroke_spacing_encode.py) · [Đánh giá](patchstudy/stroke_spacing_grade.py) · [Ext-1](patchstudy/stroke_spacing_grade_1.json) · [Ext-2](patchstudy/stroke_spacing_grade_2.json)
