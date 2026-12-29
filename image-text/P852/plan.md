# P852 · Nhắc tên hay mô tả?

Chẩn đoán 601 tên riêng, CLIP B/32 offline. P805 chưa có câu thắng trên mẫu chọn cho parrot, snail, window. Giả thuyết là cụm miêu tả hút biểu diễn về loại vật chung. Sau dấu chấm, thay tên loại bằng tên gốc, hoán đổi có/không có thuộc tính. Test 2x2 riêng sketch và photo, giữ 600 câu khác. Khóa mọi câu trước khi đo. Không thay mạo từ hay beta. So với các nghiên cứu DCLIP, WaffleCLIP, P720 và P805, chỉ thử hiệu ứng nhắc lại tên, chưa phải đóng góp thuật toán.

Dùng các truy vấn P806 tách theo nguồn khỏi P805, giữ mọi photo. Mẫu P806 đã xem để chẩn đoán, không độc lập. Không chọn theo mAP. Báo đủ 24 thay thế, xác suất top1 đối tượng, tác động lên lớp còn lại, tương tác hai yếu tố. Bootstrap nguồn 10000 lần seed42 cho AP từng lớp và bootstrap lớp cho mAP. Không đưa vào mốc chính.
2026-12-29T12:12:29.6321648+07:00
## P853 · Kiểm tra lặp trên những bản khác của cùng nguồn

Khóa tất cả phương án P852. Kiểm tra trên P807 trừ từng chỉ số P852, cùng nguồn nhưng bản vẽ khác. Tiêu chí là thay đổi AP của parrot với type_part và window với repeat_part và ảnh hưởng lên truy vấn khác lớp. Snail repeat_part làm đối chứng âm. Không chọn từ thử P853. Phân rã theo số lần các query không thuộc lớp đổi top 1 sang tên vừa sửa. Bootstrap nguồn cho mỗi lớp và lớp cho mAP, 10.000 lượt seed42. Không gọi là kiểm định độc lập.
2026-12-29T12:16:32.4882204+07:00
## P854 · Kiểm toán sai số P807 và P853

Chạy lại đúng các sketch của P853 và giữ câu mặc định ở vị trí đầu. Trong cùng worker dùng 9 hoặc 25 phương án cho phép nhân batched, trả về duy nhất điểm gốc của hai chiều, thêm hai đối chứng chéo đổi riêng phép nhân với từ điển hoặc với gallery. Kiểm tra trùng AP của cả hai bảng, thứ tự ID và nguồn. Mọi kết luận P853 so trong cùng lượt.
2026-12-29T12:25:33.7401098+07:00
## P855 · Thay đổi ngoài lớp mà không đổi từ đầu

Hậu kiểm các biến thể P853 chỉ đổi sketch. Dự đoán khi xác suất tăng ở lớp mục tiêu và có hại trên các lớp khác, một phần đáng kể mất mát xảy ra dù từ đứng đầu giữ nguyên. Phân rã đóng góp theo từng thay đổi top 1 và dấu dịch xác suất, dùng cùng tập truy vấn. Báo phần trăm hao hụt gộp của nhóm giữ nguyên từ đầu và chênh ròng với CI ghép lớp, 10000 seed 42. Không dùng để quyết định đổi prompt khi chấm.
2026-12-29T12:30:58.4642466+07:00
