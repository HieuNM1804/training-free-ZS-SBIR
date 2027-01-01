# Cùng một byte có cần địa chỉ từ ở hai phía?

Đóng băng cách đơn giản đã đo ở [thử nghiệm chia nhóm](PREFIX_REGRET_RESULTS.md). Phía sketch chọn cột theo tương quan điểm trên gallery. Phía photo chia đôi nhóm lớn nhất ở trung vị theo từ mạnh nhất cho đủ 256 mã. Lưu trung bình mỗi nhóm trên mỗi cột. Mục tiêu của đợt này là đánh giá sức mạnh của các đối chứng, chưa nhận đóng góp mới từ mã hóa.

## Cùng dữ liệu

Giữ QG rút còn 256 tọa độ, Q và G như trước. [Hashing-Baseline](https://arxiv.org/pdf/2509.14427) dùng SVD, phép quay trực giao ngẫu nhiên và truy hồi Hamming bất đối xứng. Triển khai theo phương trình 2–7, dùng bảng photo đã chuẩn hóa L2 để tìm hướng riêng bằng SVD thông qua Gram, 8 chiều, quay QR seed 42–44. So cả Hamming hai phía 8 bit và một phía ID, sketch giữ vector xác suất. Báo thêm bản có trừ trung bình của gallery. Đây là chuyển giao thuật toán, không dùng dữ liệu huấn luyện của bài đó.

Đối chứng lượng tử hóa vector 256 tâm trên M theo khoảng cách Euclid bình phương, khởi tạo k-means++ 42–44, tối đa 30 bước Lloyd, dừng nếu mã không đổi hoặc gặp giới hạn, giữ tâm cũ nếu không còn mẫu. Chỉ dựng chỉ mục không nhãn, không tối ưu encoder. Cả hai phía nhận ID gần tâm nhất rồi tra tích vô hướng. Kiểm tra thêm ID theo cosine tới tâm, điểm cosine giữa hai tâm, sketch đầy đủ chấm tâm photo, sketch theo địa chỉ từ chấm tâm photo và ID tâm sketch chấm nhóm photo trung vị. Đo điều kiện cùng giữ 256 phương án và điều kiện truy vấn không bị giới hạn. Kiểm tra phép lấy trung bình nhóm qua Dot ở tọa độ từ thắng nhất, không có bảng tương quan chéo.

Những thiết lập cần 2 vector thực để tính điểm đầy đủ được tách rõ khỏi hai ID. Dùng cùng năm thứ tự hòa với từng seed thuật toán, báo trung bình, khoảng ghép theo lớp trên từng sketch đã lấy trung bình, chưa hiệu chỉnh thử nhiều giả thuyết. Chưa dùng TU-Berlin. Mục tiêu phân tích liệu có cần chia theo từ hay chỉ cần phân nhóm có độ chính xác cao và cách chọn thứ hạng phù hợp.
