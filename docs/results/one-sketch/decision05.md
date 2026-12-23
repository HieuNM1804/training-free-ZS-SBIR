# P05 | Loại quy tắc giữ biến thiên cùng dấu

Đọc pilot05.md và pre.json trước. Chẩn đoán Ext-1, 500 sketch đã quan sát, cùng 17.100 photo. So với sym: -0.0697 điểm mAP@all, KTC 95% bootstrap 10.000 lần theo lớp, seed 42 [-0.1475, -0.0045], -0.152 ảnh đúng/top 200. Chênh AP so với hoán vị +0.1697, co L2 +0.0024, trung bình logit +0.1730.

Trong 3247 lượt ảnh đúng rơi khỏi top 200 khi lật trung bình sketch, sym lấy lại 811, shared lấy lại 808; chỉ shared lấy lại 38, chỉ sym 41. Chuyển sym → shared: 249 vào, 325 ra. Riêng 85 sketch mất ròng ở P04: -0.1260 điểm và -0.412 ảnh. Nhóm hậu kiểm, chỉ evaluator dùng nhãn; xem sq_go05/subgroup.json và contrasts.json. Chưa kiểm tra khởi động lại trên vector điểm và đổi gallery.

P06 chuyển sang kiểm tra bố cục nét: một từ có thể sống sót qua cả hai prompt dù không cần đúng vị trí các nét. Đối chiếu VCD và MASED trước khi diễn giải. Không quét hệ số P05.
