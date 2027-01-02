# Các hướng MLP cuối chưa tạo được từ điển thay thế

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP cosine | 69,16 | 64,69 |
| 3.072 hướng MLP | 35,60 | 31,40 |
| Xoay chung | 30,17 | 31,01 |
| Đảo dấu | 39,15 | 37,77 |
| Cosine sau trừ tâm logit | 46,30 | 53,64 |
| FP qua 32.875 từ | 76,73 | 65,12 |
| P376 | 76,44 | 75,32 |

**Dừng.** Cả hai CI95 so với xoay đều chứa 0. Hai từ điển khác số chiều và phân bố logit. Chưa tách được tác dụng riêng của ngôn ngữ.

[Thiết kế](VISUAL_DICTIONARY_PROTOCOL.md) · [Mã bcc8d02b](patchstudy/visual_codes.py) · [Ext-1](patchstudy/visual_codes_1.json) · [Ext-2](patchstudy/visual_codes_2.json)
