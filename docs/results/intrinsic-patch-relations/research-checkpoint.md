# Checkpoint ngày 30-11-2026

Mục tiêu tìm phương pháp training-free độc lập, đủ novelty và tăng khoảng 4–5 điểm mAP trên Semantic vẫn chưa đạt. Hai nhánh của lượt này là chọn tập từ từ gallery và kiểm tra quan hệ patch nội tại. Mã nằm trên các nhánh research/gallery-concept-cover và research/intrinsic-patch-relations.

| Cấu hình khóa | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | TU 30 lớp mAP@all / P@100 |
|---|---:|---:|---:|
| Semantic | 75,35 / 77,10 | 72,69 / 71,09 | 73,46 / 73,97 |
| Bao phủ gallery bằng 64 từ | 77,71 / 78,63 | 72,70 / 71,95 | 76,29 / 74,93 |

Kích thước 64 được chọn bằng trung bình mAP trên hai split Sketchy unseen và khóa trước khi chấm TU. TU dùng chính gallery không nhãn để chọn từ. Lựa chọn tham số trên unseen là thăm dò. Toàn bộ retrieval dùng frozen CLIP ViT-B/32, seed 42 và evaluator KD-SBIR trên hai GPU T4 của Kaggle.

Các ablation phát hiện phần tăng ở Ext-1 và TU chủ yếu đến từ chuẩn hóa lại xác suất gallery trên 64 từ. Khi query cố định, thao tác đó tương đương chia điểm cho tổng xác suất của photo trên tập từ được giữ. Đẳng thức đã được kiểm tra bằng FP64. Vì vậy mức tăng chưa chứng minh một cơ chế sửa biểu diễn xuyên miền mới.

Nhận xét ban đầu cho rằng nhánh này chỉ cải thiện ở Ext-1 cần được thu hẹp. Khi chấm cùng mAP toàn gallery, nó tăng 2,36 điểm ở Ext-1 và 2,00 điểm ở Ext-2. Khi chấm mAP@200, nó tăng 1,07 và 0,01 điểm. Các cột bổ sung là chẩn đoán cutoff, không thay thế metric chính của benchmark. Kết quả chưa đủ để phân lập toàn bộ ảnh hưởng của phân bố dữ liệu và độ sâu thứ hạng.

Phép ghép quan hệ patch dùng nguyên 49 patch trước block cuối. Trên các lỗi top-1 của Semantic, nó chọn đúng 50,98% / 47,34% trong cặp ảnh đúng và sai mạnh nhất. Đối chứng tráo cạnh chọn đúng 50,13% / 53,89%. Đây là accuracy cặp hồi cứu có dùng nhãn để chọn cặp, không phải mAP. Lượt đầu có lỗi cân bằng marginal và đã được dừng. Sau sửa, residual tối đa là 5,59e-9. Cấu hình hiện tại chưa có lợi thế nhất quán trên lỗi cần sửa.

Các nguyên lý facility location, Gromov-Wasserstein, textual inversion và sửa register đều có prior art gần. Việc chuyển một nguyên lý đã có sang SBIR cần thêm một khác biệt phương pháp có bằng chứng. Lượt này chưa xác nhận khác biệt đó. Phép khảo sát register đã có trong kho chỉ đo một lớp trên 480 photo, nên kết quả âm ở đó chưa thể khái quát tới mọi lớp của backbone.

[Kết quả chọn từ, ablation và cutoff](../../../../gallery-concept-cover/docs/results/gallery-concept-cover/results.md) · [Kết quả quan hệ patch](results.md) · [Nguồn và giới hạn phép ghép](protocol.md)
