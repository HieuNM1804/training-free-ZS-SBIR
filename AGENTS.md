# Quy tắc hiện hành cho Training-Free Zero-Shot SBIR

## Mục tiêu và novelty

- Mục tiêu là tìm một phát hiện về lỗi của CLIP khi truy hồi xuyên miền sketch–RGB, rồi phát triển cơ chế training-free giải quyết lỗi đó. Mức cải thiện kỳ vọng khoảng 10 điểm mAP so với baseline. Tăng điểm đơn thuần chưa đủ để công nhận novelty.
- Mỗi hướng phải mô tả thông tin nào bị mất hoặc bị dùng sai, điều đó xảy ra ở đâu, vì sao ảnh hưởng đến thứ hạng RGB, và cơ chế mới can thiệp vào đâu. Đối chiếu phần phương pháp và ablation của các công trình gần nhất, kể cả ngoài SBIR. CIR là nguồn tham khảo, không phải khuôn bắt buộc.
- Chỉ gọi là đóng góp mới khi có phát hiện hoặc cơ chế riêng so với prior art và có đối chứng trực tiếp. Giữ cố định các thành phần còn lại trong ablation để xác định nguyên nhân tăng điểm. Thay từ vựng, softmax, trọng số, phân cấp hoặc ghép các điểm số chỉ là đối chứng khi chưa chứng minh được cơ chế riêng.
- Bản `scope-conditioned-photo-v1/conditional` là đối chứng lịch sử cho so khớp phân bố. Kết quả của bản này không được dùng để tuyên bố novelty hoặc đánh dấu goal đã đạt.

## Luồng retrieval và baseline

- Mốc đối chứng của goal là `beta30-text-baseline-v1`. Dùng 601 từ công khai, top‑k = 8 và softmax với β = 30. Tạo embedding query từ text và xếp ảnh bằng cosine với embedding RGB. Nhánh k8 tổng đều cũ được lưu riêng.
- Hướng text retrieval phải tạo một hoặc vài embedding query từ sketch thông qua nhánh text của CLIP. Điểm truy hồi là cosine của các embedding text đó với embedding RGB gốc. Phía RGB chỉ cần image encoder.
- Cấm lấy hai vector phản hồi image–text trên cùng từ vựng rồi dot hoặc so khớp hai vector đó để thay điểm text–RGB. Quy tắc này áp dụng cả cho logit thô, xác suất sau softmax và các biến thể phân cấp. Tích vô hướng để tính cosine giữa embedding text và embedding RGB vẫn hợp lệ.
- Có thể mở rộng sang image–image có tín hiệu text nếu phần text thay đổi cách xử lý lỗi CLIP và hiệu quả của nó được kiểm chứng riêng. Mọi mở rộng vẫn tuân thủ quy tắc về điểm trên từ vựng, training-free và inductive.

## Training-free, inductive và unseen

- Chỉ dùng OpenAI CLIP ViT-B/32 đóng băng. Không train, gradient, tối ưu pseudo-token, model phụ, augmentation, trung bình prompt hay ensemble.
- Mỗi điểm inductive chỉ phụ thuộc vào một sketch, một RGB, CLIP và tài nguyên text công khai đã cố định. Không dùng sketch khác để vote, trung bình RGB, thống kê hoặc đồ thị của gallery, hay cập nhật từ vựng theo ảnh đích. Chạy transductive được phép để chẩn đoán và ghi rõ giao thức của lượt chẩn đoán đó.
- Không đưa nhãn, danh sách tên lớp hoặc mô tả tạo từ lớp unseen vào việc xây dựng phương pháp hay inference. Từ vựng công khai có thể tự nhiên trùng tên lớp. Unseen chỉ dùng để đánh giá và chẩn đoán sau inference. Chốt cấu hình trước khi chấm và không tuning trên kết quả unseen.

## Thực nghiệm và báo cáo

- Chạy tính toán thực nghiệm trên Kaggle offline. Local dùng cho mã, Git và lưu bằng chứng. Giữ từng hướng phương pháp trên nhánh `research/<method>`, ghi cấu hình và mã thực thi cho từng lượt chạy. Không push hoặc công bố.
- Dùng split unseen và evaluator KD-SBIR trên Sketchy‑Ext‑1, Sketchy‑Ext‑2 và TU‑Berlin‑Ext. So với baseline bằng cùng cấu hình đánh giá. Báo kết quả của phương pháp vừa chạy và SOTA inductive đã tự chạy nếu có. Ghi rõ kết quả từ các split đã được khảo sát trong quá trình nghiên cứu.
- Chỉ hỏi khi cần vượt phạm vi đã thống nhất. Báo kết quả khi đã chạy xong full benchmark. Người dùng quyết định khi nào dừng goal.
