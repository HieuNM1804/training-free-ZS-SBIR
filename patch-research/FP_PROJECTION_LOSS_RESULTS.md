# Phần bị bỏ còn thông tin nhưng ghép lại làm giảm mAP

|Cách đọc FP|Ext-1|Ext-2|
|---|---:|---:|
|Gốc|69,16|64,69|
|Thêm 256 hướng bị bỏ|68,39|63,79|
|Thêm 256 hướng ngẫu nhiên|68,60|63,96|
|Đủ 768 chiều trước chiếu|68,63|63,74|
|Chỉ phần bị bỏ|56,24|55,46|
|Giữ 512 chiều, bỏ co giãn|69,47|64,66|

**Dừng.** Ghép lại giảm 0,77 / 0,90. Phần bỏ chiếm 14,91% / 15,26% năng lượng sketch. Riêng nó tìm lại ít nhất một ảnh đúng trong 127/395 và 95/183 ca cả hai mốc trượt. Trung bình chỉ 1,76 / 3,30 ảnh đúng trong 200 trên hai nhóm này.

[Khóa](FP_PROJECTION_LOSS_PROTOCOL.md) · [Trích](patchstudy/pre_fp_encode.py) · [Mã](patchstudy/fp_projection_loss.py) · [Ext-1](patchstudy/fp_projection_loss_1.json) · [Ext-2](patchstudy/fp_projection_loss_2.json)
