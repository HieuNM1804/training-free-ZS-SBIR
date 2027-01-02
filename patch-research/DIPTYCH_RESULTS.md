# CLIP nhìn hai ảnh trong cùng một khung

**Dừng.** Độ chính xác cân bằng trên 10.651 / 16.975 nhóm so sánh, không phải mAP.

| Phép đo | Ext-1 | Ext-2 |
|---|---:|---:|
| Đáp ứng riêng | 55,17 | 56,62 |
| Nhìn chung | 54,80 | 56,62 |
| Phần tương tác | 49,31 | 51,85 |
| FP bốn bản | 58,58 | 52,14 |

Khoảng 95% của tương tác chứa 50 ở cả hai split. Trong nhóm chênh ít nhất hai lần, tỷ số trung vị của ca sai và đúng còn lệch (4,50 và 20,89 trên Ext-1). Cần kiểm tra FP với cùng hai photo.

[Thiết kế](DIPTYCH_PROTOCOL.md) · [Ghép](patchstudy/panel_pairs.py) · [Mã](patchstudy/diptych.py) · [Ext-1](patchstudy/diptych_1.json) · [Ext-2](patchstudy/diptych_2.json)
