# P296 · Cosine ở các ngưỡng 4, 8, 16, 32, 64

Đối chứng do người dùng yêu cầu. Giữ toàn bộ photo DD P288, 32.875 từ, β=90, không bổ sung tọa độ, không thay encoder. Mọi cosine đều chuẩn hóa L2 mỗi vector riêng, không dùng thống kê giữa ảnh. KD gốc. Tái lập DD dot và P294 hạng 32 dot. Đo cosine đầy đủ và chỉ giữ k từ sketch có xác suất cao nhất, đặt các tọa độ còn lại về 0. Tách nhánh có nhãn như P294, đặt sàn hạng k cho tên đúng ở sketch, giữ các từ khác, không cắt phân phối. Lớp thiếu tên giữ nguyên. Đây chỉ là đánh giá lại trên posterior P288 đã mã hóa độc lập, không thay cấu hình nghiên cứu. Kiểm tra sai số, hòa điểm và CI ghép theo lớp seed 42.

Đo bổ sung kiểu P288 với tên đúng hoán đổi ngẫu nhiên trong top k, seed 42–46. Đối chứng hạng 5 seed 42 dot. So cùng phân phối và cùng photo. Cả hai phép có nhãn chỉ giúp phân tích lỗi.
