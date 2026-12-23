# Các kênh quan sát từ photo chưa giải thích đúng sketch

Mục tiêu method độc lập có novelty và tăng khoảng 4–5 điểm mAP trên Semantic vẫn chưa đạt. Lượt này hoàn thành một phép thử truy hồi nghịch đảo kênh, một chẩn đoán các head nội bộ và một mô hình head bị nhiễu. Mỗi hướng có nhánh riêng. Toàn bộ tính toán chạy trên Kaggle hai T4 với CLIP ViT-B/32 đóng băng và seed 42.

| Điều kiện | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic | 75,35 / 77,10 | 72,69 / 71,09 |
| Đối chứng đã có, 128 nhóm gallery | 80,60 / 80,12 | 75,58 / 73,27 |
| Nghịch đảo kênh photo, 128 bước | 61,19 / 69,46 | 60,47 / 56,46 |
| Tích likelihood từ các head | 64,71 / 67,32 | 62,28 / 59,78 |
| Mô hình head có thể bị nhiễu | 67,14 / 68,65 | 63,20 / 60,87 |
| Mô hình head nhiễu dùng kênh ý nghĩa chung | 68,41 / 68,43 | 61,87 / 60,49 |

Các hàng retrieval chấm đủ 14.179 sketch với 17.100 ảnh ở Ext-1 và 12.694 sketch với 12.552 ảnh ở Ext-2. Các biến thể head dùng sketch gốc. Semantic, đối chứng 128 nhóm và nghịch đảo kênh dùng thêm sketch lật ngang. Đối chứng accuracy với cùng ảnh gốc đã được thực hiện trong nhánh head và vẫn giữ kết luận giảm hiệu quả.

Nghịch đảo kênh giảm lỗi tái dựng phân bố từ và tăng accuracy trên photo giữ lại, nhưng giảm accuracy trên sketch. Xóa ngẫu nhiên patch photo và khớp entropy bằng nhiệt độ chưa khắc phục được lỗi chuyển miền. Một ví dụ hai chủ thể cho thấy có thể tái dựng hoàn hảo phân bố quan sát mà vẫn suy ra sai chủ thể nếu dùng kênh photo cho một quan sát sketch. Đây là phản ví dụ minh họa, không phải chứng minh về mọi phương pháp dùng gallery.

Phép oracle dùng tên lớp thật tìm được ít nhất một head gọi đúng ở 92,79% / 90,55% sketch. Decoder không nhãn từ gallery chưa khai thác được mức này. Các đối chứng cùng template, cùng ảnh gốc, tích likelihood, head bị nhiễu và ghép head theo nội dung đều chưa vượt đầu ra tổng hợp. Accuracy oracle và accuracy giải mã là chẩn đoán, không phải mAP hay kết quả inference triển khai.

Nguyên lý của các phép thử đều có prior art. Phép nghịch đảo dùng suy luận trong hỗn hợp categorical. Phân rã head đã có trong ICLR 2024. Mô hình quan sát bị nhiễu và Sinkhorn cũng đã có nghiên cứu trước. Các kết quả hiện tại chưa chứng minh một khác biệt phương pháp đủ mạnh để công bố. [PLSI, SIGIR 1999](https://doi.org/10.1145/312624.312649) · [Phân rã CLIP, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/5085a2b8c298edeadc46b9ffe6df5f64-Paper-Conference.pdf) · [MLESAC](https://doi.org/10.1006/cviu.1999.0832)

Kết luận trong phạm vi các phép đo là độ phù hợp của decoder trên photo giữ lại chưa dự báo được ích lợi trên sketch. Chưa xác định được kênh quan sát hay biến nội bộ có thể chuyển qua hai miền đủ tốt để thành method chính. Mục tiêu nghiên cứu tiếp tục giữ nguyên. TU chưa được chấm cho các ứng viên này vì kết quả Sketchy chưa vượt đối chứng.

Rà soát thêm cho thấy tự tìm tập tên lớp từ một vốn ngôn ngữ lớn đã có prior art trong vocabulary-free recognition. CaSED dùng mô hình vision-language và cơ sở dữ liệu ngoài để tìm tên lớp. Vì vậy tự chọn một bộ từ nhỏ từ gallery cũng cần một khác biệt phương pháp cụ thể trước khi trở thành hướng đóng góp. Lượt hiện tại chỉ khảo sát hướng này, chưa chạy thuật toán khám phá bộ từ mới. [Vocabulary-Free Image Classification and Semantic Segmentation, TPAMI 2026](https://pubmed.ncbi.nlm.nih.gov/41605168/)

Các cấu hình 128 nhóm, 128 cập nhật EM, ba mức giữ patch và prior đều cho tỷ lệ head đáng tin cậy là lựa chọn thăm dò của người triển khai. Chúng không phải bảo đảm tối ưu và không chứng minh mọi mô hình trong các họ tương ứng đều thất bại. Các kết luận âm giới hạn ở công thức, ngân hàng từ và checkpoint đã thử. Các score retrieval được chấm trực tiếp bằng evaluator KD-SBIR đang dùng. Những phép accuracy chẩn đoán không được dùng làm bằng chứng đạt mục tiêu mAP.

Đọc lại oracle tên lớp đã lưu trước đây cho thấy mức tăng rất khác giữa hai split. Với đúng danh sách tên lớp ở cả hai đầu, mAP tăng từ 75,3439 lên 85,1790 ở Ext-1 và từ 72,6738 lên 75,4951 ở Ext-2. Đây là kết quả lịch sử trên toàn bộ unseen có sử dụng thông tin tên lớp trong chẩn đoán. Nó chưa chứng minh rằng tự khám phá tập từ sẽ đủ để tăng 4–5 điểm trên cả hai split, và chưa phải giới hạn trên của mọi thuật toán. [Tóm tắt và nguồn tệp](prior-oracle-summary.json)

[Chi tiết nghịch đảo kênh](results.md) · [Phân tích head](../../../../internal-report-audit/docs/results/internal-report-audit/results.md) · [Mô hình head nhiễu và retrieval](../../../../head-contamination/docs/results/head-contamination/results.md) · [Môi trường và checkpoint](environment.json)
