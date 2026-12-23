# Khả năng nhận dạng trong các head đã có của CLIP

Chẩn đoán dùng CLIP ViT-B/32 đóng băng, seed 42 và toàn bộ unseen của hai split Sketchy trên Kaggle hai T4. Mỗi attention head cuối được phân rã theo đóng góp value-output rồi chiếu qua phần tuyến tính của LayerNorm cuối và projection. Các attention head, trọng số và ảnh đầu vào giữ nguyên trong phép đọc này.

| Phép đo trên sketch (%) | Ext-1 | Ext-2 |
|---|---:|---:|
| Phân loại bằng đầu ra gốc và tên lớp thật | 82,95 | 74,80 |
| Ít nhất một head chọn đúng tên lớp thật | 92,79 | 90,55 |
| Ít nhất một head đúng sau tráo ảnh giữa các head | 37,14 | 44,88 |
| Giải mã chủ thể bằng đầu ra tổng hợp | 79,27 | 74,45 |
| Giải mã đầu ra tổng hợp, chỉ ảnh gốc | 78,56 | 73,50 |
| Giải mã chủ thể bằng 12 kênh head đúng chỉ số | 68,82 | 62,79 |
| Giải mã sau tráo chỉ số head | 24,76 | 21,71 |

Ba hàng đầu là chẩn đoán có cung cấp tên lớp thật. Tỷ lệ ít nhất một head đúng là oracle, chưa có bộ chọn head dùng được khi suy luận. Các hàng giải mã dùng 601 danh từ công khai để xây kênh từ gallery không nhãn. Nhãn chỉ dùng để chấm thành phần lớp của các nhóm sau khi kênh được tính. Các tỷ lệ này không phải mAP.

Decoder nhiều head chỉ đọc ảnh gốc. Đối chứng đầu ra tổng hợp với cùng ảnh gốc vẫn cao hơn trên cả hai split. Vì vậy thiếu phép lật ngang chưa giải thích được mức giảm của decoder nhiều head.

Đối chứng template đã đọc lại cùng các head trong hai ngân hàng văn bản. Dùng drawing ở cả hai miền đạt 69,34 / 61,58 accuracy trên sketch. Dùng photo ở cả hai miền đạt 67,07 / 60,60. Đảo cặp template đạt 67,61 / 59,21. Các giá trị đều thấp hơn đầu ra tổng hợp cùng ảnh gốc. Việc dùng cùng template chưa giải thích hoặc khắc phục được khoảng cách chuyển miền. [Mã đối chứng](decode_templates.py) · [Ext-1](template-decoding-sketchy_1.json) · [Ext-2](template-decoding-sketchy_2.json)

Phép ghép head theo nội dung dùng một coupling có marginal đều, được tính bằng 32 cập nhật Sinkhorn trên log affinity. Nó cho accuracy 69,55 / 65,19 trên sketch, so với 68,82 / 62,79 khi ghép head theo chỉ số. Trên photo giữ lại, accuracy giảm từ 96,18 / 94,71 xuống 93,44 / 91,83. Cấu hình này vẫn thấp hơn đối chứng đầu ra tổng hợp cùng ảnh gốc. Đây là phép kiểm tra giả định tương ứng giữa các head. Ghép tối ưu qua một thuật toán đã có chưa tạo novelty riêng. [Mã](assignment.py) · [Ext-1](assignment-sketchy_1.json) · [Ext-2](assignment-sketchy_2.json)

Trên photo chưa tham gia ước lượng kênh, giải mã 12 head tăng accuracy từ 92,19 lên 96,18 ở Ext-1 và từ 89,80 lên 94,71 ở Ext-2. Kết quả này đi cùng giảm accuracy trên sketch. Dữ liệu xác nhận có thông tin bổ sung trong các head, nhưng chưa xác nhận rằng cách đọc từ gallery photo có thể chuyển trực tiếp sang sketch.

Đối chứng nhân 12 lần log likelihood của đầu ra tổng hợp đạt 79,76 / 74,92 trên sketch. Đối chứng trung bình các head đạt 58,73 / 55,58. Các đối chứng kiểm tra ảnh hưởng của độ tập trung và việc chỉ lấy trung bình. Chúng chưa đem lại thuật toán vượt baseline.

Phân rã attention được so với phép chạy block gốc. Sai lệch tuyệt đối tối đa tại đầu ra attention là 0,0078125 trong FP16. Phép đọc từng head dùng hướng đóng góp đã chuẩn hóa, nên kết quả oracle cũng chịu ảnh hưởng của cách chuẩn hóa đó. Chưa có bảo đảm độc lập có điều kiện giữa các head. Vì vậy tích likelihood trong decoder là giả thuyết cần kiểm chứng, không phải một tính chất đã chứng minh của CLIP.

Phân tích đóng góp head dựa trên Interpreting CLIP’s Image Representation via Text-Based Decomposition, ICLR 2024. Việc đọc lại các head theo cách này có prior art. Phép thử hiện tại chỉ cung cấp chẩn đoán, chưa đủ novelty để trở thành contribution. [Paper nguồn](https://proceedings.iclr.cc/paper_files/paper/2024/file/5085a2b8c298edeadc46b9ffe6df5f64-Paper-Conference.pdf)

[Phân rã và oracle](audit.py) · [Đọc 601 từ](encode_public.py) · [Giải mã có đối chứng](decode.py) · [Kết quả đầy đủ](full-results.zip)
