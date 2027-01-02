# Chỉ sửa cặp gần điểm không đủ

**Cận dùng nhãn.** Chỉ đảo các cặp có tỷ số điểm không vượt R. Bảng ghi mức tăng tối đa có thể có trên nền P376 bốn bản.

| R | Ext-1 | Ext-2 |
|---|---:|---:|
| exp(0,01) | +0,126 | +0,202 |
| 1,10 | +1,193 | +1,893 |
| 1,25 | +2,768 | +4,290 |
| 1,50 | +4,953 | +7,451 |

Ext-1 ở R = 1,25 chỉ đạt tối đa 81,387. Mục tiêu P376 gốc cộng 5 là 81,442. Ext-2 dùng cận cho AP@200. Trường `still_blank` chỉ áp dụng ở đó. Đã kiểm 1.339.200 trường hợp nhỏ.

[Thiết kế](GAP_BOUND_PROTOCOL.md) · [Mã](patchstudy/gap_bound.py) · [Ext-1](patchstudy/gap_bound_1.json) · [Ext-2](patchstudy/gap_bound_2.json)
