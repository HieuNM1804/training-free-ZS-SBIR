# Chẩn đoán có thêm tên lớp: độ phủ từ vựng là một nút thắt

Phép đo dùng **danh sách lớp đích**, nên không được báo cáo như một method cải thiện baseline không biết tên lớp. Không dùng nhãn từng ảnh để xây bank hoặc xếp hạng. Đây cũng không phải giới hạn trên của mọi phương pháp.

Pilot 768 query mỗi benchmark, toàn gallery, cùng query Sketchy với các pilot hiện tại. TU-Berlin lấy seed42 từ cache đã phục hồi. Kaggle offline hai T4, CLIP B/32 đóng băng, không gradient/training.

| Từ vựng / gallery | Ext-1 mAP | Ext-2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| 601 từ, gốc | 74,054 | 74,645 | 72,019 |
| 601 từ, donor64 | 79,160 | 78,021 | 76,666 |
| Thêm tên lớp thiếu, gốc | 80,697 | 76,816 | 77,508 |
| Thêm tên lớp thiếu, donor64 | 83,895 | 79,225 | 81,258 |
| Chỉ tên lớp, gốc | 84,670 | 76,158 | 82,227 |
| Chỉ tên lớp, donor64 | 85,232 | 76,320 | 82,556 |
| Thêm từ công khai ngẫu nhiên, gốc | 74,025 | 74,672 | 71,973 |
| Thêm từ công khai ngẫu nhiên, donor64 | 79,139 | 77,979 | 76,548 |

Có 7/7/15 tên thiếu theo so khớp chữ; không đồng nghĩa thiếu toàn bộ khái niệm vì từ điển có thể có từ đồng nghĩa hoặc tên cấp khác. Thêm đúng tên cho +6,643/+2,171/+5,489 điểm; thêm số từ ngẫu nhiên bằng nhau gần như không đổi. Cần lưu ý số từ thêm của đối chứng ngẫu nhiên cũng được xác định từ tên lớp đích.

Phần tăng tập trung vào một số lớp: Ext-1 windmill +50,445, volcano +45,444, bell +30,051 điểm AP trung bình; Ext-2 windmill +38,530; TU church +59,246 và mermaid +38,207. Đây là thống kê theo lớp của pilot, không phải tăng toàn benchmark. Nút thắt không chỉ là score calibration: khả năng biểu đạt của tập concept đang giới hạn truy hồi ở các trường hợp này.

Hướng cần kiểm tra tiếp là bổ sung/khôi phục semantic concept từ nguồn công khai **không dựa vào lớp đích**, đồng thời phân biệt lexical alias với concept thật sự chưa có. Chỉ mở rộng từ điển là đối chứng novelty thấp; chưa đủ làm contribution. Các kết quả trước về WordNet và chọn từ vựng gallery phải được đối chiếu trước khi phát triển thuật toán mới.

AP và precision replay độc lập khớp dưới 2,39e-7/5,97e-8; hash nguồn và tham số trước/sau được xác minh. [Protocol](VOCABULARY_BOTTLENECK_PROTOCOL.md), [hiệu ứng từng lớp](results/vocabulary-bottleneck/remote-snapshot/class-effect.json). SHA-256 archive: `84b7860a60d6a462b0ebbc3fc5a6b779f8d84f5e17106b6f90846c0621f63bff`.
