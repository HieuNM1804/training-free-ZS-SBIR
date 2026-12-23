# Khi photo càng tập trung, nó gây lỗi ở đâu?

23/12/2026 · Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo kể cả trùng. Chỉ phân tích kết quả có sẵn. B1 dùng 601 tên, Z dùng riêng 32.875 từ. Dùng nhãn sau khi chấm. Các chênh bên dưới là chi phí quy từ thứ hạng ra điểm mAP trên toàn tập. Không thể cộng hai phía hoặc diễn giải thành mức tăng sẽ đạt được.

[Ghép cặp](role_photopairs-plan.md) · [Số](role_photopairs.txt) · [Giữ cặp](role_photocross-plan.md) · [Số](role_photocross.txt) · [Tách đối thủ](role_photofield-plan.md) · [Số](role_photofield.txt)

Ghép theo độ chênh hai tên đầu của mỗi hệ trong nhóm cùng lớp và cùng tên đầu. Chi phí ảnh sai của phía tự tin hơn giảm 0,837 ở B1 và tăng 1,429 ở Z. Chênh B1 là hiệu đáp ứng có dấu, Z là hiệu xác suất. Hai đại lượng chọn hai nhóm ảnh khác nhau.

Giữ lớp và cả hai ID đầu của B1 và Z. Dùng cùng cặp cho cả hai cách chấm. Nếu ghép theo B1, chênh chi phí ảnh sai lần lượt là −0,811 và +0,065. Nếu ghép theo Z, chúng là +0,841 và +1,387. Không đủ bằng chứng quy hai dấu ngược cho riêng đầu đọc. Ghép theo âm entropy Z còn 7.025 cặp. Chi phí khi đúng lớp giảm 0,527 và 0,644. Khi sai lớp tăng 1,184 và 2,018. Chênh kép +0,834 [−0,422, 2,174] qua 5.000 bootstrap lớp photo. Đây là mô tả có điều kiện.

Ở Z chỉ 4,33% cặp × lớp đối thủ có ít nhất một sketch chứa tên đầu photo trong hai tên đầu. Nhóm này mang +1,044 điểm, so với +0,258 kỳ vọng hoán vị. Phần vắng tên vẫn mang +0,975 [0,147, 1,791] theo lớp photo và [0,642, 1,313] theo lớp sketch. B1 còn +0,495 [0,151, 0,892]. Sự trùng tên đầu không giải thích hết chênh lệch. Vẫn có thể tên này xuất hiện ở hạng thấp hơn.

[Can thiệp dự kiến](role_photolevel-plan.md) · [Kiểm tra tổng hợp](role_photolevel_check.txt). Đã đo 130 lượt truy vấn tổng hợp trên hai hệ và năm điều kiện. Riêng khi đổi toàn vector cùng lớp, số ảnh đúng trong từng nhóm hòa giữ nguyên. Trên Z tổng hợp, thứ tự trong nhóm hòa làm AP chênh tối đa 0,001484. Đã kiểm tra kỳ vọng khi phá hòa ngẫu nhiên bằng 63 mẫu duyệt hết. Chỉ dùng kỳ vọng để kiểm chứng, giữ nguyên evaluator gốc.
