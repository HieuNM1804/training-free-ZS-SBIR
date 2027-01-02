# Photo cùng lớp chọn patch sketch tốt hơn ở cùng mức FP

Hậu kiểm có nhãn, chọn patch sketch gần FP của photo gợi ý nhất rồi chấm trên nửa `ext_` riêng. Giữ cặp lệch cosine ≤0,001. Mỗi nguồn một phiếu.

| AP trên nửa đích | Ext-1 | Ext-2 |
|---|---:|---:|
| Sketch ghép được | 5.409 | 6.815 |
| FP | 39,10 | 44,56 |
| Khác nguồn cùng lớp | 57,55 | 60,12 |
| Khác lớp | 26,41 | 30,82 |
| Δ [CI95] | 31,14 [27,39, 35,09] | 29,31 [22,76, 36,03] |

Chưa biết nhận ra photo đúng khi suy luận. Trên toàn mẫu, sau chia hòa, patch tốt ở A vẫn trong top 3 ở B 97,84 / 88,80%.

[Thiết kế](TRANSFER_CONTROL_PROTOCOL.md) · [Mã 25201ca7](patchstudy/transfer_control.py) · [Ext-1](patchstudy/transfer_control_1.json) · [Ext-2](patchstudy/transfer_control_2.json)
