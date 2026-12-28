# P228 · Khi nào thay đổi thứ tự đòi hỏi thông tin phụ thuộc truy vấn?

Đối chiếu bản HTML gốc arXiv v1 ngày 26/12/2026. Chưa kết luận tính mới. Từ khóa “CLIP modality gap candidate bias retrieval”, “readout dependent effects fixed offset”, “cross modal retrieval querybank normalisation”.

| Tiền lệ | Bằng chứng và giới hạn | Quyết định |
|---|---|---|
| [Sharma và Saxena, v1](https://arxiv.org/html/2609.36101v1), mục 3.4, phương trình 10 | Trừ hướng cố định khỏi truy vấn tương đương cộng độ lệch cho từng lớp khi so cosine sau khi bỏ hệ số chung. Bài còn tách ảnh hưởng của chuẩn ứng viên khi chiếu. Không đồng nhất độ lệch trung bình image–text với β của CLIP. | Dùng hệ quả cùng dấu cho mọi truy vấn làm kiểm tra bắt buộc trên CLIP gốc. P227 chỉ đo biên, nên P228 chuyển sang thứ tự. |
| [Liang và cộng sự, v1](https://arxiv.org/html/2612.33336v1), mục 3.2, phương trình 1 và mục 4 | Góc trung bình nhỏ có thể tạo ưu tiên chung. Thử nghiệm tách tác động của góc và hiệp phương sai. Hiệu chỉnh cần mẫu truy vấn và thống kê tập ảnh. | Kiểm định trực tiếp trên hai chiều cùng ID. Không dùng Angle-OT hay giả định sketch tương đương text. |
| [Bogolin và cộng sự, CVPR 2022](https://arxiv.org/html/2112.12777v1), mục 3.3–3.4 | Điểm chuẩn hóa có thể giảm ảnh hay được trả về. Mẫu số cố định của inverted softmax trở thành độ lệch cộng trong log. Bản dynamic còn có điều kiện kích hoạt theo truy vấn. | Kiểm định lớp ưu tiên cố định. Không dùng ngân hàng truy vấn, không loại trừ các phép hiệu chỉnh phụ thuộc truy vấn. |

P207 cung cấp các biểu diễn. P228 bổ sung phép đếm ở evaluator, lấy min hai chiều sau khi hợp nhất GPU. Nếu một cặp đổi chiều ở hai nhóm, ưu tiên cố định phải bỏ ít nhất nhóm nhỏ hơn. Không có xung đột chưa đủ chứng minh giải thích bằng ưu tiên cố định, do có thể còn chu trình dài hơn hai và ràng buộc độ lớn. Phép đếm là đối chứng cơ chế, chưa có tuyên bố tính mới của thuật toán.

Tiền lệ trực tiếp trong dự án là [P136](../P136/README.md). Phép lấy min hai hướng đã dùng khi so CLIP với FP và NP. [P137](../P137/README.md) tách lỗi còn lại, [P213](../P213/README.md) chỉ ra số đếm mỗi sketch không đủ. Khác biệt của P228 là giữ nguyên gallery trong từng so sánh, bật hoặc tắt duy nhất β cuối ở sketch, dùng CLIP gốc làm đối chứng giải tích bằng 0 và yêu cầu đổi dấu nghiêm ngoài dung sai. Việc lấy min không phải phát hiện mới.
