# Khi cùng một photo đúng được so qua hai từ điển, ảnh nào bị đẩy xuống?

[Đổi phạm vi tính AP](RANKING_DEPTH_RESULTS.md) cho chênh hiệu ứng sau trừ đầu +5,09 / +5,86 điểm. Tuy nhiên, thành phần của 100 ảnh đúng đầu có thể khác nhau giữa hai phép chấm. Dùng một thứ tự tham chiếu FP cố định, chỉ sau chấm lấy 100 ảnh đúng có cosine FP cao nhất của mỗi sketch. Giữ nguyên danh tính nhóm đầu và còn lại khi đánh giá P376 và C. FP dùng chung checkpoint nên không độc lập thống kê với hai phép chấm.

Với ảnh đúng i, đặt e là số ảnh sai đứng trước nó ở mỗi thứ hạng. Ảnh đúng đổi chỗ với nhau sẽ không tự làm đổi e. Đo thay đổi số đối thủ vượt lên e_C − e_P, thay đổi log(1+e) và precision tại hạng thật của chính ảnh đó. Đẳng thức cho thay đổi log điểm từng cặp bỏ hằng số chỉ theo sketch là

$$d=\log[U/(U+V)]-\log b.$$

U và V là phần khớp trong và ngoài 1.363 từ chung, b là xác suất photo ở trong tập chung. Đo riêng từng phần và tổng. So với một phân nhóm ngẫu nhiên 100 ảnh đúng cố định theo seed 42. Xác minh tổng các phần precision khôi phục đúng chênh AP@all. Báo tác động với mọi lớp, nhóm có tên trong tập và khi bỏ bốn lớp giao. Không bỏ ứng viên, mọi nhóm đều chỉ phục vụ hậu kiểm.

**Dự đoán**. Ở các ảnh đúng có FP cao, C làm tăng log(1+e) nhiều hơn ở nhóm còn lại và làm giảm precision tương đối. Nếu đổi chuẩn là thành phần chi phối, −log b trung bình nhóm FP cao sẽ thấp hơn phần còn lại trong khi phần log tỷ lệ có độ chênh nhỏ hơn hoặc ngược chiều. Kiểm tra CI 95% bootstrap ghép lớp 10.000 lần seed 42. Chỉ dựa vào tín hiệu FP để thiết kế cơ chế theo từng cặp nếu hiệu ứng trên cùng ảnh cùng chiều ở cả hai split và vượt ngẫu nhiên. Nếu khác chiều, dừng giả thuyết chuyển được từ hạng list sang mức bằng chứng FP. Không dùng hạng hay ngưỡng top K làm đầu vào phương pháp. Không mở TU.
