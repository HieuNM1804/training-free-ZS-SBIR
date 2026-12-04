# Quy tắc nghiên cứu Training-Free Zero-Shot SBIR

## 1. Mục tiêu

Tìm một phát hiện có giá trị về lỗi của CLIP trong SBIR và xây dựng cơ chế training-free giải quyết trực tiếp lỗi đó. Mục tiêu hiệu năng là cải thiện khoảng **10 điểm mAP tuyệt đối** so với baseline. Kết quả cần chứng minh cả nguyên nhân của lỗi lẫn tác dụng của can thiệp. Người dùng quyết định khi nào kết quả đủ để dừng goal.

## 2. Baseline và cách tính điểm retrieval

- Baseline cố định là `beta30-text-baseline-v1`, dùng 601 từ Open Images công khai, **β = 30**, **top-k = 8**. Giữ nguyên phép biến đổi trong mã baseline đã chạy. Từ điểm cosine sketch–text, lấy top 8, tính trọng số bằng `softmax(30 × cosine)` và tổng hợp các embedding text tương ứng. Xếp hạng ảnh bằng cosine giữa embedding query tạo từ text và embedding RGB gốc của CLIP.
- Ưu tiên phát triển từ `sketch → embedding text → cosine với RGB`. Kiểm tra thực nghiệm giả thuyết rằng bước chuyển sketch thành text làm mất thông tin hữu ích cho việc xếp hạng. Từ vựng 601 từ và hai tham số trên là cấu hình của baseline. Phương pháp mới có thể dùng biểu diễn text hoặc tài nguyên text công khai khác nếu chúng độc lập với các lớp test. Prompt như `a photo of …` được phép dùng với từ vựng công khai.
- Có thể thử retrieval kết hợp cosine image–image và image–text, hoặc cơ chế khác khai thác pretrain image–text của CLIP. Nếu kết hợp hai tín hiệu, phải chỉ ra nhánh ảnh khôi phục thông tin nào còn thiếu, xử lý domain gap sketch–RGB ra sao và đo đóng góp của cả nhánh ảnh lẫn nhánh text bằng ablation. CIR là một hướng tham khảo.
- Cấm dùng dot product hoặc độ tương đồng giữa hai vector phản hồi trên cùng từ vựng làm điểm retrieval, kể cả với logit, posterior hay biến thể phân cấp. Điểm `cosine(embedding text, embedding RGB)` là hợp lệ. `scope-conditioned-photo-v1/conditional` chỉ là đối chứng lịch sử cho kiểu so khớp phân bố.

## 3. Training-free, inductive và zero-shot

- Chỉ dùng OpenAI CLIP ViT-B/32 gốc, đóng băng. Can thiệp được thực hiện trong forward pass hoặc bằng phép tính trực tiếp trên đặc trưng. Cấm huấn luyện, fit tham số trên dữ liệu benchmark, gradient, tối ưu pseudo-token và dùng model phụ. Trong giai đoạn này cấm augmentation, trung bình prompt, ensemble và ghép nhiều trick chỉ để tăng điểm.
- Điểm inductive cho một cặp chỉ dùng chính sketch và RGB đó, CLIP đóng băng và tài nguyên công khai độc lập với benchmark. Cấm vote giữa nhiều sketch, lấy trung bình RGB, dùng thống kê hoặc đồ thị của gallery, và xây từ vựng từ gallery. Transductive được phép trong lượt chẩn đoán có ghi rõ giao thức.
- Được dùng unseen để kiểm tra failure case, đặc trưng nội bộ và giả thuyết. Nhãn, danh sách lớp và mô tả lấy từ lớp test chỉ dùng ở bước đánh giá hoặc phân tích. Cấm dùng chúng để tạo prompt, từ vựng hoặc làm đầu vào inference. Cấm tuning phương pháp theo điểm unseen. Từ vựng công khai có thể tự nhiên trùng tên lớp. Khóa phương pháp và cấu hình trước lượt chấm chính thức. Ghi rõ split nào đã được khảo sát trong quá trình nghiên cứu.

## 4. Prior art, chẩn đoán và novelty

1. Đọc phương pháp, phân tích và ablation trong các công trình gốc về training-free CLIP ở classification, segmentation, retrieval, localization và các bài toán liên quan. Ưu tiên nghiên cứu về cách đặc trưng hình thành qua layer, attention, token, domain gap và modality gap. Chủ động khảo sát thêm các hướng ngoài những ví dụ đã nêu.
2. Phân tích dự đoán sai của baseline trước khi quy lỗi cho một thành phần. Mỗi giả thuyết cần chỉ ra CLIP đang mất hoặc dùng sai thông tin nào, hiện tượng xuất hiện ở đâu, vì sao làm sai thứ hạng RGB, prior art đã xử lý đến đâu và có thể can thiệp training-free bằng cách nào.
3. Kiểm chứng nhiều giả thuyết bằng diagnostic experiment có đối chứng. Khi thử một can thiệp, giữ các thành phần còn lại cố định và kiểm tra dự đoán của giả thuyết trên những ca lỗi liên quan. Loại hướng thiếu bằng chứng rồi chọn cơ chế thuyết phục nhất để phát triển thành phương pháp đầy đủ.
4. Novelty có thể là một hiện tượng SBIR chưa được chỉ ra, một giải thích mới có bằng chứng hoặc một cách can thiệp có đóng góp riêng so với prior art. Nếu kế thừa một cơ chế, phải chỉ rõ phần kế thừa và phần đã chứng minh thêm. Đổi từ vựng, k, β hoặc trộn điểm chỉ có giá trị đối chứng khi chưa có phát hiện đi kèm.

## 5. Benchmark và báo cáo

- Dùng đúng loader, split seen/unseen và evaluator của KD-SBIR. Chấm toàn bộ query và gallery theo split chính thức. So với baseline trên cùng giao thức. [Kho mã KD-SBIR](https://github.com/HieuNM1804/KD-SBIR)

  | Benchmark | mAP | Precision |
  | --- | --- | --- |
  | Sketchy-Ext-1 | mAP@all | P@100 |
  | Sketchy-Ext-2 | mAP@200 | P@200 |
  | TU-Berlin-Ext | mAP@all | P@100 |

- Chạy thực nghiệm trên Kaggle offline. Local dùng cho mã và lưu bằng chứng. Giữ mỗi hướng trên một nhánh `research/<method>` và lưu cấu hình, phiên bản mã và kết quả để tái lập.
- Báo kết quả chính thức sau khi phương pháp vừa chạy đã hoàn tất cả ba benchmark. Bảng kết quả dùng baseline cố định để tính mức cải thiện và chỉ đưa thêm SOTA inductive nếu đã tự chạy cùng giao thức. Ghi rõ bằng chứng cho cơ chế và phần đóng góp mới.
