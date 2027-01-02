# Trộn FP với cực đại patch không đủ +5

**Dừng.** Với mọi trọng số từ 0 đến 1, kể cả chọn riêng theo từng sketch bằng đáp án, cận tăng so FP gốc là +3,745 / +4,782.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP gốc | 69,159 | 64,692 |
| FP hai hướng | 69,765 | 65,389 |
| Trộn đều | 70,641 | 66,623 |
| Cận trên, trọng số chung | 70,792 | 66,873 |
| Cận trên, riêng mỗi sketch | 72,904 | 69,474 |

Cận dùng nhãn, không phải điểm truy hồi. Không áp dụng cho trọng số theo cặp hoặc biểu diễn mới. Kiểm 145.152 trường hợp nhỏ.

[Thiết kế](FP_MAXIMUM_BOUND_PROTOCOL.md) · [Mã 0337b34f](patchstudy/fp_maximum_bound.py) · [Ext-1](patchstudy/fp_maximum_bound_1.json) · [Ext-2](patchstudy/fp_maximum_bound_2.json)
