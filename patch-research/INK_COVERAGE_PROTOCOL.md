# Có thể tăng độ phủ nét ở lưới 7 × 7 bằng cách chỉ đổi bước lấy patch?

[P431](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P431/README.md) quan sát cùng ảnh nguồn, những sketch có nhiều vị trí mang nội dung riêng hơn đi cùng +4,50 / +7,72 điểm AP. Chi tiết, người vẽ và hình dạng vẫn có thể khác nhau. [Thí nghiệm mã vị trí](POSITION_FACTORS_RESULTS.md) cho thấy chi phí khi đổi trục mã. Lần này cố định 49 mã vị trí, thay đổi điểm lấy mẫu trên đúng từng ảnh.

**Giả thuyết**. Nếu hình vẽ nhỏ làm ViT bỏ phí quá nhiều ô, tăng số ô có nét trong khi giữ nguyên nét ở từng cửa sổ sẽ cải thiện đối sánh, đặc biệt ở nhóm hình vẽ có cạnh dài không quá 160 pixel (thừa ít nhất hai bề rộng patch). Đây là can thiệp vào số ô và mức chồng lấn. Độ phủ biểu kiến có thể tăng khi nhiều ô cùng sao chép một nét.

Từ ảnh 224 đã qua tiền xử lý chuẩn, tìm hộp bao pixel có trung bình RGB dưới 128. Căn giữa một hình vuông có cạnh bằng cạnh dài của hộp, tối thiểu 32, nền ngoài ảnh trắng. Ảnh rỗng dùng nguyên khung 224. Cố định cách làm tròn xuống tọa độ góc trái trên. Bốn trạng thái được tính độc lập.

1. Gốc Q của P376.
2. Chỉ tịnh tiến để căn giữa, cùng kích thước pixel.
3. Nội suy song tuyến tính cả hình vuông lên 224, giữ tỷ lệ hình và lưới liền mạch.
4. Trạng thái kiểm định. Lấy bảy cửa sổ rộng 32 theo mỗi trục, mép đầu và cuối trùng biên hình vuông. Sáu bước bằng nhau trước khi làm tròn đến pixel gần nhất. Dùng trực tiếp từng cửa sổ với conv1 gốc và mã vị trí gốc. Mỗi pixel trong cửa sổ giữ cường độ ban đầu. Một số pixel có thể xuất hiện nhiều lần. Không trộn đặc trưng với ảnh gốc.

Tất cả dùng Q, photo B, 32.875 từ, hệ số 90, toàn gallery. Đo số ô có nét và số ô có tọa độ lấy mẫu khác nhau và có nét. Tách nhóm cạnh ≤160 đã định trước. Chạy hai split cùng cấu hình, báo P@K, mAP, trắng top 200, hạng đúng đầu tiên, bootstrap ghép lớp 10.000 lần seed 42, kiểm tra tính độc lập ở đầu vào sketch và khi chấm cặp, giữ trùng theo evaluator. Chỉ theo đuổi đổi bước như một ứng viên khi thắng ảnh gốc và hai đối chứng cả hai split, có lợi thế rõ cho sketch nhỏ. Nếu chỉ phóng ảnh có lợi, cần phân biệt tính liên tục đường nét và độ dày của nét ở bước sau. Không mở TU-Berlin. Không coi thay đổi stride hay zoom thông thường là đóng góp mới.
