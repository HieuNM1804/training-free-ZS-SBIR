# Độ giảm có ích hơn xác suất còn lại?

Cùng từ, chênh log xác suất B ≤0,01. Chọn photo thuộc lớp mà từ đạt ≥50 AP ở nửa kia. Hậu kiểm 18.393 / 26.132 cặp trên 823 / 891 từ. Cân bằng hai chiều, mỗi từ một phiếu.

| % đúng | Ext-1 | Ext-2 |
|---|---:|---:|
| FP | 36,81 | 41,59 |
| Patch cao nhất | 43,86 | 46,80 |
| FP thấp nhất khi bỏ một kết nối | 41,74 | 43,89 |
| Ít giảm log xác suất nhất | 66,92 | 60,25 |

Dòng cuối cần kiểm soát FP ban đầu. CI theo lớp cố định đối thủ đã ghép, có cả CI theo từ. Đây chưa phải mAP.

[Khóa](PHOTO_STABILITY_PROTOCOL.md) · [Mã](patchstudy/photo_stability.py) · [Ext-1](patchstudy/photo_stability_1.json) · [Ext-2](patchstudy/photo_stability_2.json)
