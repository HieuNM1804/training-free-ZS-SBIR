# Có từ đúng nhưng vẫn nghiêng về lớp sai

[Hậu kiểm](TAIL_SPECIFICITY_PROTOCOL.md), loại tên đích. Ghép hai chiều, đếm mỗi sketch tối đa một lần mỗi hàng.

|Điều kiện|Ext-1|Ext-2|
|---|---:|---:|
|Đối thủ thắng trong 32 từ đầu cả hai nửa|3.409|3.901|
|Trong đó, phiếu 33–512 vượt lại đối thủ|1.096|1.250|
|Vượt mọi đối thủ|651|807|
|Cận tăng khi sửa hoàn hảo hàng hai|+3,79|+4,31|
|Cận nếu chỉ sửa hàng ba|+1,94|+2,37|

**Dừng cách đếm phiếu.** Khi cả FP và P376 trượt top 200, gần 84% / 96% lượt đối đầu có từ hữu ích nhưng chỉ 4,55% / 4,20% đủ phiếu thắng lại. Các tỷ lệ tính theo lượt trước khi gộp. Cận dùng nhãn, giữ P376 ngoài nhóm.

[A100 74df4a4a](patchstudy/tail_specificity.py) · [Ext-1](patchstudy/tail_specificity_1.json) · [Ext-2](patchstudy/tail_specificity_2.json)
