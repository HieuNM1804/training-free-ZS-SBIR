# Phép kiểm tra trước khi chọn cơ chế truy hồi

## Giả thuyết và tiêu chí quyết định

Một sketch và một ảnh khác vật thể cùng lớp có thể cho biết cùng một số phân biệt giữa các từ công khai thông qua các vùng, ngay cả sau khi loại các điểm có thể dự đoán từ ảnh toàn cục và điểm vùng trung bình. Nếu mối liên hệ chỉ xuất hiện với ảnh nguồn của bản vẽ, nó chưa giải thích được truy hồi theo lớp.

Dùng seed 42, chọn 64 ảnh nguồn khác nhau mỗi lớp và một bản vẽ thật cho mỗi nguồn trên mỗi split Sketchy. Chia các từ công khai thành hai phần cố định. Tách phần điểm CLIP của bốn vùng (bốn góc bằng nhau, mỗi vùng được đưa về kích thước đầu vào) có thể được giải thích tuyến tính bằng điểm toàn ảnh và trung bình bốn vùng của cả hai hình. Tất cả hệ số ước lượng trên phần từ thứ nhất. Dùng các tương phản còn lại của miền này để dự báo vùng của miền kia, rồi tính phần phương sai dự báo ở các từ chưa dùng. Đổi vai hai miền và hai phần từ rồi lấy trung bình. Đây là phép đo trên những cặp đã xác định trước bằng baseline.

Đối với mỗi sketch, loại đúng ảnh nguồn khỏi gallery và giữ cặp kề nhau đầu tiên trong top 200 của Semantic Dot gồm một ảnh đúng lớp và một ảnh sai. Giữ riêng nhóm baseline đúng và nhóm baseline sai, cân bằng hai nhóm và các lớp khi đánh giá. Đối chứng tráo thứ tự bốn vùng độc lập cho từng từ ở phía ảnh. Đối chứng này giữ cả bốn giá trị cho mỗi từ, toàn bộ điểm gốc và trung bình vùng. Ghi thêm trường hợp dễ gồm ảnh nguồn, một ảnh nguồn khác cùng lớp và một ảnh từ lớp khác được chọn ngẫu nhiên. Những sketch thiếu cặp kề nhau vẫn tham gia phép đo dễ.

Điều kiện để phát triển cơ chế vùng này là ở cả hai split, cận dưới bootstrap 95% theo lớp của xác suất ưu tiên ảnh đúng vượt 50%, và của chênh lệch so với đối chứng tráo vùng vượt 0. Chiều chênh lệch phải giữ khi bỏ các lớp trùng nhau giữa hai split. Phép thử khám phá này dùng nhãn để tạo các cặp và đánh giá. Điểm R² âm trên từ giữ lại là một kết quả hợp lệ. Các từ dùng chung một text encoder. Hai split của Sketchy chưa kiểm tra được cặp miền độc lập.
