# Tên đúng giải thích phần lớn lợi thế

**Hậu kiểm có nhãn**, nhóm khớp [một token](PATCH_NAME_INFORMATION_RESULTS.md), trung bình hai nửa photo.

|mAP|Ext-1|Ext-2|
|---|---:|---:|
|P376|75,31|74,96|
|Chỉ dùng tên thật|97,29|97,70|
|Chỉ đổi xác suất tên thật ở P376|87,47|88,59|
|Ô chọn bằng tên thật|86,44|84,41|
|Bỏ tên khỏi P376|64,36|68,07|
|Bỏ tên khỏi ô đã chọn|74,41|75,05|

Bỏ tên cả hai bên còn +10,05 [6,81, 13,38] / +6,98 [3,15, 10,96]. Nhưng toàn ô kém thay riêng xác suất tên 1,03 / 4,18. Thay riêng xác suất từ đầu FP đạt 76,06 / 73,26. Dừng chọn cả ô theo một tên.

[Khóa](PATCH_NAME_CONTROL_PROTOCOL.md) · [A100 997a1eb2](patchstudy/patch_name_control.py) · [1](patchstudy/patch_name_control_1.json) · [2](patchstudy/patch_name_control_2.json)
