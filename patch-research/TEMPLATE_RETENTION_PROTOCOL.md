# Đổi miền của câu có làm CLIP nhầm danh tính từ?

[Những ảnh sát điểm](WORD_SENSITIVITY_RESULTS.md) có hai từ khớp trội khác nhau ở hơn 81% biên đầu đúng/sai. [Bỏ từ ngoài THINGS](CORE_COMPETITION_RESULTS.md) kéo một số tên hữu ích ra khỏi cuộc so sánh. [Thay xác suất từ bằng mô hình lặp](CHALLENGER_RESULTS.md) không khắc phục được. Giả thuyết khác là từ thực sự giúp đối sánh phải được CLIP phân biệt với các tên khác ngay cả khi đổi ngữ cảnh photo sang drawing và ngược lại. Dự đoán từ trội bên ảnh đúng giữ được tỷ lệ biên phân biệt cao hơn bên ảnh sai khi hai ảnh gần bằng điểm P376.

Với 32.875 ID đã khóa, tạo hai ma trận vector đơn vị D, P bằng “a drawing of a {token}.” và “a photo of a {token}.”. Cho

$$m_i(X,Y)=\min_{j\ne i}\frac{X_i^\top(Y_i-Y_j)}{\|Y_i-Y_j\|_2},\qquad
w_i=\left[\min\left(\frac{m_i(P,D)}{m_i(D,D)},\frac{m_i(D,P)}{m_i(P,P)}\right)\right]_0^1.$$

Ký hiệu ngoặc vuông là chặn vào [0,1]. Biên dương là khoảng cách đến mặt phân cách gần nhất của tên i trong hệ tọa độ đích. Chia cho biên chính tên đó để tách tác động của mật độ tên. Lấy trường hợp xấu hơn vì cả hai chiều đều phải giữ tên, cho trọng số 0 nếu nhầm ít nhất một chiều. Đo độ nhạy này hoàn toàn bằng chữ trước khi xem điểm ảnh. Biên hình học đã có tiền lệ trong [phân lớp theo nguyên mẫu](https://proceedings.mlr.press/v162/voracek22a.html), [FreeDom](https://arxiv.org/abs/2412.03297) đã dùng từ làm cầu nối giữa các miền. Chưa coi đây là đóng góp mới hoặc phép đo trực tiếp khả năng vẽ.

Kiểm định chính giữ nguyên thứ hạng P376 của từng sketch. Lấy tối đa 8 biên đúng/sai đầu tiên có từ trội khác nhau và chênh log điểm ≤0,01 bằng cách lọc sau khi lấy 8 biên đầu. Xem tỷ lệ chọn đúng khi ưu tiên w cao, hòa chia đôi, cân bằng hai thứ tự. Báo riêng biên quanh hạng 200, trung bình mỗi sketch, hai chiều, biên tuyệt đối, độ giống hai câu, biên nội miền, điều kiện đúng hai chiều, thuộc C, hoán vị w seed 42. Giữ cả tên hiếm.

Kiểm tra tính hữu dụng bằng cách chỉ giảm xác suất tên của photo theo w, chuẩn hóa lại rồi chấm q·p như P376. Báo thêm bỏ chuẩn hóa lại, chỉ chia, chỉ kiểm tra nhầm hai chiều, biên nội miền, đồng dạng hai câu, hoán vị w và đối chứng thay prompt photo trực tiếp. Cùng FP, P376, C. Báo mAP, P@K, tỷ lệ trắng, hạng đầu, CI ghép lớp seed 42, số truy vấn khó hồi phục, kiểm tra độc lập từ đặc trưng. Không dùng ảnh khác để chọn tên, không đổi β=90, không mở TU. Chỉ theo đuổi cơ chế này nếu dự đoán thắng 50% ở cả hai split, đạt mốc +5 và tạo lợi thế rõ ràng trước P376 và các đối chứng đơn giản.
