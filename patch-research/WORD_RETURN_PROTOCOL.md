# Từ nào được ảnh khác xác nhận?

[Phân tích bỏ từ](OMITTED_WORDS_RESULTS.md) cho thấy từ chưa bao giờ dẫn đầu có thể hữu ích. Chọn theo tần suất sau gộp rất mạnh ở cả hai split. Kiểm tra xem tần suất có thể thay bằng độ lặp lại giữa hai ảnh, nhờ đó nhận ra từ ít phổ biến mà không cần biết lớp đích hay danh sách sketch.

## Mô hình và dự đoán

Rút ảnh i đều trên tập photo nguồn, rút từ W theo hàng p_i = softmax(90 G_i Tᵀ) của CLIP. Rút j đều trong 200 ảnh gần i theo G, loại chính nó, rồi rút U theo p_j. Ký hiệu m_i là trung bình p_j. Đặt

$$R(w) = P(U=w|W=w)-P(U=w)
= \frac{\sum_i p_{iw}m_{iw}}{\sum_i p_{iw}}-\frac{1}{n}\sum_i m_{iw}.$$

Số hạng trừ dùng phân bố ở đầu đến vì đồ thị có hướng. Nếu hoán vị hàng m độc lập, kỳ vọng của R bằng 0 đúng theo từng từ. Cùng từ có thể lặp ở ảnh khác mà không từng đứng đầu. Giữ b từ R lớn nhất tối đa hóa tổng lợi ích tìm lại từ so với ghép độc lập với tiên nghiệm trọng số bằng nhau cho mỗi từ trong ngân sách. Đẳng thức không dự báo AP và không đảm bảo từ chỉ đối tượng chính.

Sau khi phát hiện từ, loại đồ thị. Mỗi photo mới và từng sketch độc lập dùng softmax trên S theo [thí nghiệm chuyển giao](LEXICAL_TRANSFER_PROTOCOL.md), Q và G giữ nguyên. Mốc chính là b=64, kích thước lũy thừa hai gần 56 và 94 từ từng thắng. Đo độ nhạy 32, 128, 256. Không chọn lại ngân sách theo kết quả. Cùng số từ, so với tần suất p, tần suất QG, R với j=i, hoán vị hàng m seed 42, và R chưa trừ nền. Xét riêng giao của danh sách với nhóm từ chưa từng thắng. Mốc FP, P376, QG. Đánh giá cả toàn gallery và hai nửa chéo theo đúng cách trước. Thống kê độ bao phủ từ đóng góp điểm lớn nhất theo định nghĩa lần trước và AP theo lớp, cả khi rút từng lớp khỏi đánh giá. Nhãn chỉ ở đánh giá.

Chấp nhận lợi ích của cơ chế nếu thắng được chọn theo tần suất sau gộp và tự đối chiếu ở cả hai split với bằng chứng ghép theo lớp. Nếu chỉ thắng FP, báo rõ là chưa đủ. Xác suất có điều kiện và trừ nền là phép thống kê thông dụng. [CaSED](https://papers.neurips.cc/paper_files/paper/2023/hash/619cbddb92b8c6fecaf2b86463153be9-Abstract-Conference.html) và [Semantic Category Discovery](https://github.com/Visual-AI/SCD) là tiền lệ cần tách khỏi việc lập từ điển không dùng tên lớp. Chưa nhận tính mới. Không dùng TU-Berlin.
