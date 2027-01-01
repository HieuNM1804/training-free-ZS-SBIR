# Thay riêng thành phần bậc hai của đối sánh trực tiếp

[Chẩn đoán thứ tự](WORD_GEOMETRY_RESULTS.md) cho thấy giữ hiệp phương sai logit chưa giữ được ích lợi của từ, nhưng bỏ thành phần song tuyến chỉ mất 1,70 / 1,28 điểm. [Chẩn đoán cặp](DIRECT_WORD_MATCHES_RESULTS.md) cho thấy FP có thêm thông tin trong một số so sánh sát điểm. Kiểm tra đúng một giả thuyết. Từ vựng đặt trọng số quá lớn lên những hướng ảnh mà nhiều cách gọi cùng mô tả. Thay phần tương tác bậc hai của phép so bằng hình học FP cùng tổng độ nhạy có thể giữ lợi thế từ, đồng thời tránh mất ảnh đúng.

## Công thức và giới hạn

Với T là N vector từ đơn vị từ CLIP, đặt $A(x)=\log\frac{1}{N}\sum_w\exp(90\,x^\top T_w)$. Điểm P376 trên thang log là $K=A(Q+B)-A(Q)-A(B)$. Viết $C=90^2\mathrm{Cov}(T)$ với mẫu số N. Thành phần bậc hai khi đồng thời đưa Q và B về 0 là $D=Q^\top C B$. Lấy phần còn lại bằng phép trừ chính xác. Không xấp xỉ chuỗi Taylor tại hệ số 90. Ma trận vô hướng gần C nhất theo chuẩn Frobenius là $\lambda I$ với $\lambda=\mathrm{tr}(C)/512$.

Phép thử chính là $K-D+\lambda F_s^\top F_p$ với F là FP. Đây là giả định thay cơ sở hình ảnh của phần bậc hai sang FP, không phải đẳng thức hay đảm bảo phần bậc cao có ý nghĩa cụ thể. Kiểm tra quan trọng nhất là $K+\lambda F_s^\top F_p$ để xác định việc loại D có cần thiết. Giữ tham số 90 và điểm FP cố định. Các đối chứng khác gồm chỉ thay hướng bằng Q và B, chỉ đổi bộ đọc giữ C, bỏ D, trừ một C xoay ngẫu nhiên có cùng phổ, và FP, P376. Kiểm tra công thức qua logsumexp, cặp độc lập. Chỉ tiếp tục lập luận thay bậc hai nếu nó hơn cộng trực tiếp ổn định trên cả hai split, giữ mốc +5 so với FP và giảm tỷ lệ trắng so P376.

[Whitened CLIP](https://arxiv.org/abs/2505.06934) nghiên cứu phép biến đổi tuyến tính cho likelihood. [IsoCLIP](https://arxiv.org/abs/2603.19862) phân tích các projector cho đối sánh cùng modality. Phép tính lần này được thực hiện ở hàm điểm phi tuyến, không học phép biến đổi từ dữ liệu và không dùng điểm hay thống kê của gallery. Các công thức cumulant và chuẩn Frobenius là công cụ thông dụng. Không nhận tính mới trước khi tách khỏi phép cộng và đối chiếu tài liệu thêm.

[Điều kiện trực tiếp](GOAL.md) và [giao thức đánh giá](DIRECT_GAP_PROTOCOL.md) giữ nguyên. Hai split dùng phát triển, không dùng TU-Berlin.
