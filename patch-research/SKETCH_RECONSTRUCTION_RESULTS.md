# Tái dựng bằng hướng của patch sketch

|mAP|FP|Tái dựng|Bỏ attention|Xoay|Đổi vai|P376|
|---|---:|---:|---:|---:|---:|---:|
|Ext-1|69,16|69,92|69,82|69,15|69,80|76,44|
|Ext-2|64,69|66,15|66,42|64,66|64,99|75,32|

**Dừng.** Chênh FP +0,76 [−0,12, 1,61] và +1,46 [0,45, 2,42]. Chênh so với bỏ attention +0,10 và −0,27, cả hai CI95 chứa 0. Nếu được dùng nhãn để chọn FP hoặc tái dựng cho mỗi sketch, chỉ tăng 2,06 / 2,86 so FP. Cận này chỉ áp dụng cho hai bảng xếp hạng đã đo.

[Khóa](SKETCH_RECONSTRUCTION_PROTOCOL.md) · [A100 17f47553](patchstudy/sketch_reconstruction.py) · [Ext-1](patchstudy/sketch_reconstruction_1.json) · [Ext-2](patchstudy/sketch_reconstruction_2.json)
