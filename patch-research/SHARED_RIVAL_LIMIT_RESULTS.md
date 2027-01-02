# Chọn để thắng một đối thủ chưa đủ

Hậu kiểm trên hai nửa photo, đổi vai rồi lấy trung bình. Ba hàng cuối dùng nhãn nửa chọn để lấy một trong FP và 49 patch.

|mAP trên nửa còn lại|Ext-1|Ext-2|
|---|---:|---:|
|FP|69,21|63,31|
|P376|76,47|74,68|
|Patch gần FP|67,01|62,04|
|AUC trước đối thủ FP|74,24|66,90|
|AUC trước lớp sai ngẫu nhiên|74,70|70,43|
|AP|83,23|81,95|

**Dừng chọn theo một đối thủ.** So lớp sai ngẫu nhiên −0,45 [−2,22, 1,13] và −3,53 [−11,39, 2,20]. Chỉ sửa khi FP và P376 cùng bị một lớp lấn át đóng góp +1,32 / +1,84 so FP. Đây là đo dư địa.

[Khóa](SHARED_RIVAL_LIMIT_PROTOCOL.md) · [A100 ef7a7aa1](patchstudy/shared_rival_limit.py) · [Ext-1](patchstudy/shared_rival_limit_1.json) · [Ext-2](patchstudy/shared_rival_limit_2.json)
