# P207 · Tắt riêng β ở sketch, giữ β ở photo

Khóa ngày 26/12/2026, trước khi chạy. Tiếp nối P204 và P205. Các hàng FP đối xứng của P205 đã xem một phần, các dự đoán cho đầu đọc CLS gốc và Best202 chưa chấm đủ bốn ô. P204 không cho phép cộng hai hiệu ứng đo trên hai đường photo khác nhau. Khác biệt có thể do đường đọc, do miền hoặc do biểu diễn qua từ.

Trên CLIP gốc, CLIP gốc qua từ và sketch FP với photo Route qua từ, lần lượt bật tắt dịch cuối ln_post.bias hai phía. Giữ nguyên gamma và phép chuẩn hóa. Dùng một ảnh RGB, một lượt CLIP ViT-B/32, không seen, một nguồn 32.875 token, một cosine. Ext-1, đầy đủ gallery và bản trùng. Đo riêng CLIP, VisualCross, TextNative và Best202 cho thiết kế hai thành phần. Đo hiệu số chênh lệch trên cùng sketch.

Dự đoán mạnh cần bác bỏ nếu tắt sketch và giữ photo không hơn cả ba ô còn lại trên mỗi đường. Đòi hỏi từng CI95 ghép cụm 25 lớp có cận dưới dương, tăng ở ít nhất 17 lớp, sửa nhiều cặp hơn hỏng, tăng hits200, biên đúng sai và sửa ròng ở phần khó chung. Bootstrap 10.000, seed 42. So sánh cá thể có điều kiện theo lớp tách riêng. Nếu chỉ thấy trên đường đọc có từ thì không kết luận β là lỗi chung của CLIP. Mốc +2 so đối chứng mạnh giữ nguyên. Đây là thí nghiệm giải thích, không dùng để chọn tham số hay mở split khác.
