# Ảnh hưởng của MLP lên vị trí patch

**Hậu kiểm có nhãn.** Chọn theo AUC ở một nửa, chấm đúng vị trí ấy trên sketch gốc ở nửa kia. Giữ đầu đọc FP của mỗi photo. mAP hai chiều.

|Thành phần cộng vào patch|Ext-1|Ext-2|
|---|---:|---:|
|Không thêm|79,68|78,29|
|Chung 49 ô|79,90|78,59|
|Tráo ô|65,38|66,96|
|Riêng từng ô|82,00|80,70|
|Đầy đủ|82,44|81,20|

Ghi đầy đủ hơn ghi chung 2,54 [1,92, 3,20] / 2,60 [1,69, 3,69]. Bản riêng trùng vị trí gốc 81,87% / 79,58%. Chọn và đọc ngay trên bản tráo vẫn đạt 81,03 / 81,11. Chưa thể suy ra MLP tăng tổng thông tin. Kiểm tra hướng ghi khi thiếu nhãn.

[Khóa](PATCH_WRITE_PROTOCOL.md) · [A100 0500d7ed](patchstudy/patch_write.py) · [Ext-1](patchstudy/patch_write_1.json) · [Ext-2](patchstudy/patch_write_2.json)
