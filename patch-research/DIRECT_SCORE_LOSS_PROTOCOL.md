# Khi nào phép đối sánh qua từ làm mất ảnh đúng?

[Thí nghiệm 8 cấu hình](DIRECT_GAP_RESULTS.md) cho thấy đổi phép so khớp vừa tăng AP vừa làm nhiều truy vấn mất hết ảnh đúng. [P201](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/f91d5e30/experiments/visual_posterior_geometry/plan.md) từng so các phép chuẩn hóa. [P567](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/4f833f9a/image-text/P567/README.md) từng hạ từ đứng đầu khi giữ nguyên trật tự. Lần này xét truy vấn P376 mất ảnh đúng dù FP thu được nhiều ảnh đúng hơn phân vị 95% của danh sách ngẫu nhiên theo lớp. Đo riêng chiều ngược và toàn tập.

## Thiết kế

Giữ nguyên Q, B và T của P376. Đặt $p_x(t)=\mathrm{softmax}(t T x)$. Điểm gốc là $p_q(90)^\top p_b(90)$. Kiểm tra hai mức tập trung cho mỗi phía, hệ số 90 và 45. Mức 45 tương ứng lấy căn xác suất rồi chuẩn hóa tổng bằng 1. Thử đủ bốn kết hợp để đo thay đổi khi làm phẳng phía sketch, photo hoặc cả hai. Đây là can thiệp cơ chế, không chọn nhiệt độ tốt nhất hay nhận việc đổi nhiệt độ làm phương pháp mới. Đo thêm đối chứng cosine của xác suất hai bên tại 90 để tách hệ số chuẩn photo khỏi thứ tự từ.

Trên nhóm FP có số ảnh đúng vượt phân vị và P376 trắng, chọn hậu kiểm ảnh đúng tốt nhất theo P376 và ảnh sai đúng tại biên 200 của P376. Xem cặp này có bị xếp sai từ đầu khi chỉ xét tương quan tuyến tính giữa các logit (giới hạn hệ số về 0 sau khi loại hằng số, hiệp phương sai), hay bị đảo khi xác suất tập trung. Trên nhóm ngược dùng ảnh đúng tốt nhất theo P376 và ảnh sai thứ 200. Đo mọi cặp đó tại 1/4, 1/2, 3/4 và toàn hệ số, không đổi cặp theo mức. Tính cả hai đường làm phẳng bất đối xứng. So với tỷ lệ thực sự lấy lại được ít nhất một ảnh đúng trong 200 khi cho toàn bộ ứng viên cạnh tranh. Hậu kiểm theo cặp không dùng đưa ra điểm retrieval.

Một khả năng khác là FP có thông tin riêng nhờ cách đọc ảnh. Kiểm tra lại cosine Q và B trên cùng cặp và tỷ lệ có kết quả đúng của cùng sketch. Giữ nguyên tiêu chí [mục tiêu](GOAL.md) và evaluator, seed phá hòa 42, bootstrap lớp ghép 10.000 lượt. Từ điển cố định 32.875 token. Không có liên kết liên ảnh, không dùng TU-Berlin.
