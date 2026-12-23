# Kết quả nghiên cứu ngày 29-11-2026

Các lượt mới chạy trên Kaggle với hai T4, CLIP ViT-B/32 đóng băng và seed 42. Mục tiêu method độc lập, có novelty và tăng khoảng 4–5 điểm mAP trên Semantic vẫn chưa đạt.

| Phép thử | Ext-1 mAP | Ext-2 mAP | Kết luận hiện tại |
|---|---:|---:|---|
| Semantic có sketch gốc và lật ngang | 75,35 | 72,69 | Mốc so sánh cùng phiên |
| Ghép thứ tự góc quay | 10,11 | 25,34 | Không đủ tín hiệu để truy hồi độc lập |
| IsoCLIP, bỏ 100 hướng ở mỗi đầu phổ | 52,90 | 55,87 | Sửa projection cải thiện cosine nhưng còn thấp hơn Semantic |
| PCA 256 chiều từ 601 danh từ | 58,40 | 62,06 | Đối chứng từ prior art, chưa có contribution mới |
| Đọc block cuối một lần, chỉ ảnh gốc | 74,59 | 71,58 | Đối chứng của phép đọc lặp |
| Đọc block cuối tám lần, chỉ ảnh gốc | 74,44 | 71,17 | Trạng thái thay đổi nhỏ dần nhưng mAP giảm |

Các hàng mAP dùng toàn bộ 14.179 / 12.694 sketch và 17.100 / 12.552 ảnh. Ext-1 dùng mAP toàn gallery và P@100. Ext-2 dùng mAP@200 và P@200. Precision, điểm từng truy vấn và mã nằm trong báo cáo từng nhánh.

Phép đổi CLS giữa sketch và photo là chẩn đoán trên các cặp ảnh được chọn hồi cứu bằng nhãn. Nó đạt tỷ lệ chọn đúng 45,78% / 46,31% trên các lỗi Semantic đứng đầu. Đối chứng chỉ cộng hiệu CLS đạt 45,91% / 44,22%. Hai số này là tỷ lệ thắng trên cặp khó. Chúng không đo mAP và chưa đủ xác nhận lợi ích nhất quán của việc chạy lại attention và MLP.

Phép đọc trạng thái trung gian cũng chưa xác nhận việc lớp cuối làm mất thông tin nhận dạng. Projection cuối được huấn luyện cho đầu ra cuối nên accuracy thấp của lớp sớm còn có thể do phép đọc không phù hợp. Nhãn và tên lớp thật chỉ dùng trong chẩn đoán đó.

Cấu hình hiệu năng đã đo chọn batch 128 và hai worker cho mỗi GPU. Benchmark 6.144 ảnh được cache, ba lần cho mỗi cấu hình, đạt trung vị 1.720 ảnh/giây trên hai GPU. Lượt TU đầy đủ mất 29,19 giây trích đặc trưng và 19,91 giây lập chỉ mục/chấm điểm từ cache. Thời gian này phụ thuộc cache, CPU và phần việc, chưa đo tải dữ liệu từ đầu.

[Ghép góc quay](../../../../rotation-correspondence/docs/results/rotation-correspondence/results.md) · [Đọc lớp trung gian](../../../../residual-evidence-audit/docs/results/residual-evidence-audit/results.md) · [Đối chứng projection](../../../../projector-controls/docs/results/projector-controls/results.md) · [Đổi trạng thái](results.md) · [Đọc lặp](../../../../frozen-state-recurrence/docs/results/frozen-state-recurrence/results.md) · [Prior art và giới hạn novelty](literature-evidence.md)

Mỗi hướng có nhánh riêng. Mã, kết quả, archive và checksum đã lưu local. Những kết quả này giữ mục tiêu nghiên cứu ở trạng thái chưa hoàn thành.
