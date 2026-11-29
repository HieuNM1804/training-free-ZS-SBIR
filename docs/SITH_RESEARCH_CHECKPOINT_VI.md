# Checkpoint SITH và khả năng diễn giải từ điển

**Chưa đạt mục tiêu contribution mới và tăng 4–5 mAP.** Giữ goal active. Không đề xuất dùng bản thích nghi SITH này làm method chính.

Đã hoàn thành hai phép thử có liên hệ: can thiệp phổ VO theo task do sketch đề cử, rồi kiểm tra việc gán nghĩa cho các hướng bằng đối chứng từ điển và hướng ngẫu nhiên. Tất cả tính toán chạy trên Kaggle offline hai T4 với CLIP ViT-B/32 đóng băng; không gradient, training, checkpoint mới hoặc dữ liệu phụ. Các commit chỉ lưu local.

Pilot retrieval dùng 768 query seed 42 mỗi split và toàn gallery. Can thiệp query-task giảm **0,560/0,976 mAP**, không vượt hoán đổi hệ số. Khoảng **95,98%/95,62%** hệ số chạm sàn 0,8. Vì thế không có bằng chứng rằng mức điều chỉnh semantic cụ thể đang sửa lỗi cross-domain.

Audit reconstruction có 256 target mỗi loại. Atom từ điển được tái tạo chính xác, nhưng hướng SITH chỉ được giải thích khoảng **4,85% năng lượng**, so với **4,4–4,5%** của hướng ngẫu nhiên qua cùng decoder. Đây là phần năng lượng hình học trong bài toán năm atom, không phải phần trăm thông tin semantic. Chênh lệch nhỏ có thật; chưa chứng minh tương đương thống kê giữa hai điều kiện và cũng chưa chứng minh circuit đã được xác định.

Đã kiểm tra số học của solver trên support được chọn, QR/SVD, identity intervention, trước/sau parameter hash, per-query metrics, IDs và checksum artifact. Những kiểm tra này không thay thế novelty, khả năng tổng quát hóa hoặc tính nhân quả. Không chấm TU-Berlin. Hai split Sketchy đã được dùng nhiều lần để thăm dò.

Khác biệt với tác giả gồm checkpoint, tài nguyên dictionary, mean reference và dùng top-16 từ của query thay danh sách lớp của bài toán phân loại. Do đó giữ nhãn **prior-art adaptation, novelty thấp, cần phát triển thêm**, đồng thời dừng cấu hình này sau kết quả âm. Dyslexify được kiểm tra nhưng không triển khai: cấu hình ViT-B công bố dùng ViT-B/16 LAION, không phải ViT-B/32 OpenAI hiện hành.

Yêu cầu còn thiếu vẫn là một cơ chế thống nhất có giả thuyết cross-domain được đối chứng ủng hộ, khác prior art về nguyên lý và đạt khoảng +4–5 mAP trên full benchmarks với đánh giá chuyển giao theo khóa. Không đổi mục tiêu thành hoàn thành một bộ đối chứng.

[Pilot SITH](SITH_QUERY_RESULTS_VI.md) · [Audit dictionary](DICTIONARY_AUDIT_RESULTS_VI.md) · [Kiểm chứng](results/sith-dictionary-identification/remote-snapshot/verification.json). Commit pilot: `7062b59`; commit audit: `2713904`.
