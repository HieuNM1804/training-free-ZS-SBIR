# P275 · Độ lớn trước LayerNorm có lấn át tín hiệu vị trí?

P272 cho thấy nội suy token ở vị trí mới kém dùng patch thực sự, trong khi P252 chỉ thay số lần đếm. Xóa hoặc hoán vị các mã vị trí từng gây hại ở a212d0a7d644. Mới ở đây là can thiệp vào độ lớn từng thành phần trước khi cộng. Trong mỗi ô, gọi c_i và p_i là phần sau khi trừ trung bình theo kênh của conv1 và mã vị trí. Sau LN trước gain, hướng của c_i+p_i phụ thuộc tỷ lệ ||p_i||/||c_i||. Nếu c_i lớn các ô này có thể mất vai trò hình học. Độ lớn cũng có thể cung cấp tín hiệu thật, hoặc hai đại lượng gần như hằng.

Khóa thử nghiệm. Đặt a_i=||c_i||/sqrt(mean_j ||c_j||²) trên 49 patch của chính một sketch. Thay c_i+p_i bởi c_i+a_i p_i, giữ nguyên CLS và mọi vị trí, không xử lý ảnh. Đo tách ảnh hưởng độ lớn với tráo a_i bằng hoán vị seed42, dùng nghịch đảo a_i, đồng nhất độ lớn p_i, và đối chứng c_i/a_i+p_i để kiểm tra hệ quả số của epsilon. Một vector qua Route, dot 90 như P241. Không thay photo. Ghi hệ số biến thiên ||c||, tỷ lệ trung vị và độ phân tán của độ lớn vị trí tương đối chỉ làm chẩn đoán.

Giữ nếu tăng ≥1,5 trên cả hai split, CI95 theo lớp dương, hơn tráo và nghịch đảo và mạnh hơn ở nơi tỷ lệ dao động lớn. Nếu lợi ích chỉ từ chuẩn hóa token thông thường thì novelty yếu, không phát biểu đóng góp độc lập. Tất cả kết quả trên 40 sketch/lớp là phát triển, không thay thế full.

## Tổng kết

Bác bỏ. Cân bằng tín hiệu patch và vị trí mất 3,052 và 5,203 điểm. Tác động qua chuẩn hóa nội dung gần trùng ở cả hai split.
