# Bỏ hướng FP của giấy trắng và 49 patch

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| Gốc bỏ 50 hướng | 70,29 | 66,60 |
| FP bốn bản | 70,77 | 67,84 |
| Trừ điểm trắng | 68,91 | 68,95 |
| Bỏ một hướng | 71,23 | 68,69 |
| Tráo chiều | 70,48 | 67,81 |
| Bốn bản bỏ 50 hướng | **71,97** | **69,60** |

So FP gốc +2,81 / +4,91. Riêng phép chiếu +1,20 [0,44–1,98] / +1,76 [0,51–3,18]. Ở [cặp cố định](MATCHED_MARGINS_RESULTS.md), độ chính xác cân bằng tăng 0,72 / 0,74 điểm phần trăm. Khoảng 95% Ext-1 chứa 0. Chưa đủ chứng minh cơ chế sửa lỗi lớn.

[Thiết kế](CANVAS_SPAN_PROTOCOL.md) · [Mã 8e9700bc](patchstudy/canvas_span.py) · [Ext-1](patchstudy/canvas_span_1.json) · [Ext-2](patchstudy/canvas_span_2.json)
