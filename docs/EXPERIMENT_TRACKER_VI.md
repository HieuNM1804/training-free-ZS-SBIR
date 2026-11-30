# Theo dõi thí nghiệm và novelty

Cập nhật01/12/2026. Chưa có method được xác nhận đủ novelty và đạt mục tiêu thực nghiệm. Mọi tính toán chạy trên Kaggle offline, CLIP B/32 đóng băng, không gradient/training. Các hàng full và pilot phải được đọc riêng.

Phiên Kaggle mới đã được khôi phục và kiểm chứng. [Oracle theo từng phía](TARGET_SIDE_ORACLE_RESULTS.md) cho thấy lỗi nhận dạng lớp của sketch là nút thắt chính khi đã biết vocabulary đích: query oracle98,875/99,754/94,758, gallery oracle86,090/76,302/86,215 trên cùng768 query. Đây là số dùng nhãn trực tiếp để xếp hạng, không báo như method. Multicut ở nhánh research/multicut-target-control đã được kiểm chứng và loại: joint15,495/14,011/31,974, với mọi sketch bị gộp thành một cụm. Best full cấu hình cố định vẫn84,404/77,509/82,268 và novelty thấp.

## Các cấu hình full mạnh nhất đã kiểm chứng

| Cấu hình | Ext1 | Ext2 | TU | Vai trò |
|---|---:|---:|---:|---|
| Semantic | 75,342 | 72,687 | 73,459 | Baseline |
| Donor64 | 80,137 | 75,729 | 78,132 | Novelty thấp |
| Independent Bayesian cut | 80,784 | 78,748 | 77,305 | Mức tăng đồng đều mạnh; contribution chưa chứng minh |
| DualPrompt + donor64 | 80,834 | 76,513 | 78,397 | Tổ hợp prior art |
| WaffleCLIP + donor64 | 80,341 | 75,873 | 79,284 | TU cao nhất trong bảng; thiếu Ext2 |

Sau khi người dùng cho phép dùng toàn bộ unseen và nhãn, full confirmation của một cấu hình cố định **bổ sung tên lớp còn thiếu + donor64** đạt **84,404/77,509/82,268**. Cấu hình này dùng danh sách tên lớp để xây bank, không dùng nhãn từng mẫu để xếp hạng. Nó đạt mốc điểm số trong protocol mới nhưng vẫn có novelty thấp. [Bảng đầy đủ và kiểm chứng](TARGET_VOCABULARY_FULL_RESULTS.md). Các hàng bên trên giữ nguyên điều kiện từ điển công khai trước đó; không xem hai mức thông tin là một so sánh có cùng đầu vào.

[Bằng chứng full Bayesian cut](INDEPENDENT_CUT_RESULTS_VI.md) và [các tổ hợp](TWO_MECHANISM_RESULTS_VI.md). Không chọn cấu hình khác nhau theo benchmark để tạo một hàng kết quả.

## Những phép thử mới đã đóng

| Cơ chế | Pilot | Delta mAP Ext1/Ext2/TU | Quyết định |
|---|---|---|---|
| [Register transfer](KURTOTIC_REGISTER_RESULTS.md) | 256 | -4,50/-3,79/-8,87 | Loại; thêm token đã gây giảm mạnh |
| [Tái sử dụng patch](NATIVE_REGISTER_RESULTS.md) | 256 | -0,51/-0,63/-0,12 | Loại; không hơn các đối chứng neuron/receiver |
| [ZERO voting](ZERO_SBIR_RESULTS.md) | 256 | -2,44/-2,93/-4,00 | Loại; thua trung bình xác suất trên cùng view |
| [Chọn view theo entropy](ZERO_CROP_RESULTS.md) | 256 | +1,46/+0,72/+0,88 | Novelty thấp; không hơn chọn crop lớn một cách có ý nghĩa |
| [Panda](PANDA_SBIR_RESULTS.md) | 768 | +0,03/+0,46/+1,70 | Thua trừ mean ảnh gốc trên cả ba split |
| [GramLoop](GRAMLOOP_SBIR_RESULTS.md) | 256 | +1,01/-0,12/+0,62 | Gate lệch vị trí bằng hoặc tốt hơn; loại |
| [ZERO với tên lớp đích](ZERO_TARGET_RESULTS.md) | 256 | +1,71/-2,33/+1,55 | Novelty thấp; không cải thiện đồng đều, thua mean trên cùng19 view ở cả ba split |
| [Cắt hoàn toàn CLS→patch](CLS_COMPLETE_CUT_RESULTS.md) | 256 | -64,70/-61,56/-67,23 | Chẩn đoán âm; cả sketch và photo đều suy giảm, không phát triển thành method |

Các delta dùng baseline của đúng cohort, không so mAP tuyệt đối giữa các cohort.

## Ý tưởng cơ chế chưa đứng vững

Can thiệp concept vào hidden state nhằm đọc phản ứng của nội dung ảnh: [pilot](CONCEPT_PROBING_RESULTS_VI.md) giảm10,24/9,01 điểm và thua tráo concept. Sai lệch preimage của construction ban đầu là một giới hạn; [kiểm tra đại số](PREIMAGE_FEASIBILITY_RESULTS_VI.md) không tự tạo bằng chứng retrieval.

Suy luận khái niệm chung giữa hai domain: [ablation](SHARED_CONCEPT_RESULTS.md) không tạo lợi ích riêng so với phân hoạch độc lập. Bayes factor quy về log tích vô hướng posterior; không thể coi đổi tên suy luận là nguyên lý mới.

Chưa gọi hướng nào là novelty đã được xác nhận. Ngày01/12/2026, người dùng cho phép tạm thời dùng toàn bộ unseen, cả ảnh và nhãn. Full confirmation với tên lớp đã hoàn tất; từng báo cáo phải chỉ rõ nhãn tham gia construction, lựa chọn hay chỉ evaluation. Không gradient/training vẫn là ràng buộc tuyệt đối.
