# Giới hạn của việc sửa riêng các cặp gần bằng điểm

Đặt trước khi đọc điểm ứng viên từ nhật ký GPU. Không tạo ứng viên mới. Dù có dấu hiệu khác biệt khi ghép cùng cosine, các cặp kề nhau chưa chắc giải thích được nhiều điểm mAP. Đo cận trên dùng nhãn **chỉ cho phân tích sau truy hồi**, ở hai dung sai đã dùng trong [chẩn đoán](support-protocol.md). Không sử dụng cận này để thay đổi kết quả hay chọn tham số.

Với một truy vấn, gọi $s_j$ là cosine gốc của photo đúng thứ j theo thứ tự giảm dần. Giả sử mọi photo sai có cosine lớn hơn $s_j+\varepsilon$ bắt buộc vẫn ở trước photo đúng tương ứng. Các cặp còn lại được phép sắp xếp có lợi nhất theo nhãn. Đặt $F_j$ bằng số photo sai bắt buộc đứng trước ảnh này. $F_j$ không giảm theo j. Trong j photo đúng đầu tiên của bất cứ thứ tự khả dĩ nào, ít nhất một ảnh phải có cosine gốc không vượt $s_j$. Do đó vị trí ảnh đúng thứ j không thể nhỏ hơn $j+F_j$. Cận đồng thời đạt được khi đặt từng ảnh đúng theo thứ tự cosine và cho qua mọi ảnh sai trừ các ảnh bắt buộc đứng trước. Khi ấy

$$
\mathrm{AP}_{\max}(\varepsilon)=\frac1P\sum_{j=1}^{P}\frac{j}{j+F_j},\qquad \varepsilon\in\{10^{-4},10^{-3}\}.
$$

Báo mAP cận và mức tăng tối đa trên fixed-prefix. Dùng toàn bộ truy vấn và ảnh, không hạn chế các ảnh phải có đủ cả hai đối tác kề trên và kề dưới. Đây là tập rộng hơn phép chẩn đoán. Kiểm tra kết quả với phép đếm trực tiếp. Nếu mức tăng tối đa vẫn không đủ để đạt 71,39, thiết kế chỉ sửa các cặp gần bằng điểm không đáp ứng được mục tiêu. Cận này không áp dụng cho ứng viên thay biểu diễn có thể thay đổi thứ tự ở mọi khoảng cách.
