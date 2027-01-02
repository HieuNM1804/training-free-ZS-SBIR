# Bỏ phần ghi chung của MLP 11 ở sketch

|mAP toàn gallery|Ext-1|Ext-2|
|---|---:|---:|
|FP|69,16|64,69|
|P376|76,44|75,32|
|Bỏ phần chung|69,50|68,03|
|Chỉ đổi value|69,67|67,84|
|Chỉ đổi attention|68,96|64,94|
|Bỏ MLP|65,62|67,32|
|Chỉ giữ phần chung|65,39|62,77|
|Trừ tâm toàn trạng thái|65,21|66,75|

**Dừng.** So FP +0,34 [−1,20, 1,76] / +3,34 [1,18, 5,62]. Dùng nhãn chọn giữa hai bản chỉ tăng 1,96 / 4,82. Nhóm FP dưới 50 và P376 từ 50 tăng 5,89 / 11,10. Nhóm cả hai dưới 50 tăng 0,93 / 1,09. Phân nhóm theo AP chỉ để mô tả.

[Khóa](FP_SHARED_WRITE_PROTOCOL.md) · [A100 7c3087da](patchstudy/fp_shared_write.py) · [Ext-1](patchstudy/fp_shared_write_1.json) · [Ext-2](patchstudy/fp_shared_write_2.json)
