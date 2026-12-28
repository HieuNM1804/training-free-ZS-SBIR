# P294 · Phải vào top 5 mới có lợi cho truy hồi?

Chỉ phân tích sau chấm. Giữ photo DD, 32.875 token và mọi trọng số sketch khác. Đặt sàn cho trọng số tên chuẩn bằng trung điểm hai trọng số ở hạng k−1 và k của sketch, với k = 512, 128, 32, 6, 5. Không thay ca đã vượt sàn hoặc thiếu từ. Không chuẩn hóa lại, như P293. Đo từng ranh giới đã dùng trong P289 và đối chứng sát hạng 5, không chọn tham số đánh giá. Kiểm tra lợi ích mAP còn bao nhiêu khi không tăng số lần top 5. Theo dõi sai số hòa ở ranh giới k. Nhãn chỉ ở evaluator, cấm tính điểm này vào mục tiêu 80.
