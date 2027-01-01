# Một bảng duy nhất cho cả hai đầu của truy hồi

[Kết quả bỏ đồ thị](INDEPENDENT_ADDRESS_RESULTS.md) cho thấy 250 / 236 từ từng thắng trong 256 từ phổ biến nhất của CLIP photo gốc. Thử bỏ bước tách trung vị và bỏ cả ma trận tương quan riêng. Câu hỏi là liệu một bảng mô tả sự mơ hồ khi gán từ cho ảnh có đủ để quyết định địa chỉ sketch và thứ hạng photo. Giữ nguyên OpenAI CLIP ViT-B/32 gốc ở cả hai phía, không sửa attention trong phương pháp chính.

## Phép chiếu sau khi đã nén photo

Chọn 256 từ có xác suất trung bình cao nhất từ 32.875 token của CLIP ở tập nguồn. Tính lại xác suất mỗi ảnh trên 256 từ, nhiệt độ nghịch 90. Photo nhận ID từ cao nhất. Tập mã photo hoạt động gồm các từ đã từng đứng đầu ở nguồn. Nếu từ mạnh nhất của ảnh mới không có nhóm, lấy cực đại trong tập hoạt động. Mỗi nhóm r có n_r ảnh, hàng B_r bằng trung bình các phân bố trong nhóm.

Với q là phân bố từ của một sketch, s=Bq là điểm kỳ vọng của mỗi nhóm. Chọn cột c của chính B để biểu diễn s bằng cách tối thiểu hóa sai số hiệu điểm giữa mọi cặp photo nguồn khi cho phép đổi thang dương chung. Tương đương chọn c có tương quan cao nhất với s trên các hàng B, trọng số bằng n. Trả về ID c. Ảnh mã r nhận điểm B_rc. Có thể tính trực tiếp từ B và n mà không giữ thống kê bậc hai hay điểm ảnh. Mỗi sketch chỉ dùng một ID, kể cả khi c chưa từng có nhóm photo. Bảng được lập trước khi có bất kỳ sketch nào.

Đối chứng chính trên cùng B gồm từ mạnh nhất, chỉ đường chéo, khớp trung bình tổng, chọn nhóm gần q theo cosine, dùng Bq chọn nhóm rồi chấm B tại ID ấy hoặc chấm hai tâm, đảo vai hàng và cột với cùng ID, bỏ trọng số n và tính từ hiệp phương sai trước gộp. So với mã sketch của Q cũ và giữ q liên tục, FP và P376. Toàn gallery và chia đôi rời ảnh như trước, năm seed phá hòa trên các bảng. Đối chiếu tính điểm với công thức cộng hiệu từng cặp trên mẫu, kiểm tra tái hiện mã nguồn. Không dùng TU-Berlin. Phép chiếu là công cụ có sẵn. Chỉ cân nhắc đóng góp nếu bỏ đồ thị, bỏ ma trận thứ hai và dùng encoder gốc vẫn đạt mức tăng yêu cầu, đồng thời giải thích được ưu thế trước đối chứng mạnh. Bản này chưa đo tốc độ hoặc làm tròn kiểu dữ liệu.
