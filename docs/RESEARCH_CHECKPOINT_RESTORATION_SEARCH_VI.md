# Checkpoint: circuit sufficiency và discrete text search

**Mục tiêu contribution mới và cải thiện 4–5 mAP chưa đạt.** Goal vẫn active. Những kết quả dưới đây chỉ thu hẹp các giả thuyết, không thay thế tiêu chí hoàn thành.

| Thử nghiệm | Bằng chứng mới | Quyết định |
|---|---|---|
| Khôi phục circuit khái niệm từ sketch vào nền trắng/xám | Hai nền đều giảm mAP trên cả hai split; native tail, self-restoration và batch checks đạt | Bác bỏ cấu hình đã chọn; không dò thêm layer hoặc số neuron |
| Search chuỗi tối đa ba danh từ bằng forward CLIP | Source cosine tăng gần mọi query, nhưng retrieval kém Semantic Dot; khoảng một nửa query tăng source fit vẫn giảm AP so với caption một từ | Giữ đối chứng novelty thấp; không tăng beam/chiều dài sau kết quả âm |
| Audit uncertainty prior art | Mã uCLIP adversarial dùng gradient; confidence và rejection không tự chứng minh tăng mAP full-query | Không chạy nhánh gradient; không coi calibration là contribution retrieval |

Khôi phục circuit dùng 768 query mỗi split. Discrete search dùng 256 query mỗi split và baseline được chấm lại trên đúng mẫu đó. Hai phép thử không dùng chung baseline số học. Cả hai giữ gallery đầy đủ, frozen OpenAI CLIP ViT-B/32, từ điển 601 từ được duyệt, không gradient/training và chạy trên Kaggle offline. Nhãn chỉ được dùng sau khi tạo thứ hạng để đánh giá. Không chấm TU-Berlin trong lượt này.

Đã lưu source, per-query AP/precision, mô tả sinh ra, query IDs, tensor checksums và kiểm tra vận hành. Checksum và verifier chỉ chứng minh những phép đo cụ thể đã ghi, không chứng minh novelty, tính nhân quả hay khả năng chuyển giao.

Các yêu cầu còn thiếu trước khi hoàn thành: một cơ chế thuật toán thống nhất có cơ sở khoa học chưa bị đối chứng bác bỏ; khác biệt thực chất với prior art; cải thiện đủ lớn trên full benchmark với cùng evaluator; kiểm tra hiệu quả tính toán và chuyển giao theo cấu hình đã khóa. Không có yêu cầu nào được thay bằng số lượng pilot hoặc commit.

Nguồn chi tiết: [Restoration](SUFFICIENCY_RESULTS_VI.md), [Discrete search](DISCRETE_SEARCH_RESULTS_VI.md), [Uncertainty scope](UNCERTAINTY_PRIOR_ART_SCOPE.md). Commit restoration: `9db9855`; commit discrete search: `217eb25`. Không push hoặc publish. Các hướng failed được giữ nguyên để lượt nghiên cứu tiếp không lặp lại.
