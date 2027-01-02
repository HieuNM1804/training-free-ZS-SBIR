# Giới hạn của việc tách nhóm theo FP

**Dừng mọi cách chỉ xen kẽ hai nhóm này.** Trên Ext-1, ngay cả khi có nhãn vẫn chỉ tăng tối đa 3,04 điểm so FP gốc.

| mAP | Ext-1 | Ext-2 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| FP hai hướng | 69,77 | 65,39 |
| Trộn tối ưu có nhãn | 72,20 | 72,40 |
| Nhóm tráo, trộn tối ưu có nhãn | 70,10 | 69,94 |

Trong top 200, ở các cặp liền hạng khác nhóm và chỉ có một ảnh đúng, nhóm FP thắng mọi patch đúng 33,91% / 34,46% sau cân bằng. Cận chỉ áp dụng khi giữ thứ tự trong mỗi nhóm. Đã kiểm 30.948 trường hợp nhỏ.

[Thiết kế](FP_ORDER_BOUND_PROTOCOL.md) · [fp_order_bound](patchstudy/fp_order_bound.py) · [C++](patchstudy/fp_order_dp.cpp) · [Ext-1](patchstudy/fp_order_bound_1.json) · [Ext-2](patchstudy/fp_order_bound_2.json) · [Tái lập và CI](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/2105e446/patch-research/FP_ORDER_BOUND_RESULTS.md)
