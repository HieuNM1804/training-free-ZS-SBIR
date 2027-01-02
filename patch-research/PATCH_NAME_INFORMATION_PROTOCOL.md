# Biết đúng tên đã đủ chọn một ô qua text?

[Đợt trước](PATCH_WORD_AUC_RESULTS.md) đọc ô qua ảnh. Sau [thử hai từ](PATCH_WORD_LOCATION_RESULTS.md), giữ toàn phân bố patch và photo B. Theo [FILIP](https://openreview.net/pdf/e8f6807c88ea1d0d0090f2c381f21739b217efb9.pdf), xét 49 ô. Chọn ô cho xác suất tên cao nhất. Đối chứng cosine thô, tên đứng đầu Q, FP, tên tráo và ô gần FP.

**Hậu kiểm.** Dùng tên thật sau khi khóa bảng AP. Báo riêng lớp có đúng một ID và nhóm khó. Đo cả chọn bằng AP trên A, chấm B rồi đảo vai. Tách tên khỏi việc biết photo đúng. Chỉ theo hướng đoán tên nếu biết tên đạt +5 so P376 cả hai split có ID và chênh tối đa 3 với chọn theo AP chéo. [Mốc](GOAL.md).
