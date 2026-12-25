# P198 · Cơ sở và phép phản chứng

Tra 26/12/2026, non-backtracking graph neural network, CLIP image encoder keys values, conditional attention feedback. [Park và cộng sự, TMLR 2024, hình 3 và công thức 5](https://openreview.net/pdf?id=64HdQKnyTc) đã loại thông điệp từ nơi nhận trên cạnh có hướng. Cấm nhận ý tưởng tránh đường quay lại là mới. [Gandelsman và cộng sự, mục 6](https://arxiv.org/html/2406.04341v3) nêu giới hạn khi không xét đường query và key. Chưa xác lập ưu tiên phát hiện.

Phép thử can thiệp vào key của j riêng cho từng nơi nhận i. Giả thuyết là i ưu tiên j vì chính i vừa ảnh hưởng j qua attention 10. Tính lại sau MLP 10 khi ngắt đường i vào j rồi giữ nguyên value và query gốc ở block 11. Nếu sai lệch do tín hiệu quay về qua value hoặc chỉ do cường độ can thiệp thì Key không thắng đủ đối chứng. P194 đo đường khác ở block 12 và chỉ tạo động lực nghiên cứu. P198 không loại mọi ảnh hưởng của i từ các tầng sớm hơn.

Chi phí cao do tính lại MLP 10 cho 49 trạng thái có điều kiện mỗi ảnh. Dùng batch con cho gallery, một truy vấn mỗi lần. Lưu duy nhất vector 512 chiều cho từng điều kiện. Kết quả giả lập xác minh phép tính, chưa có điểm Ext‑1 tại thời điểm khóa mã. Không dùng văn bản, ảnh bổ sung hay cập nhật tham số.
