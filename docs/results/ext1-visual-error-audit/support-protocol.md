# Có phải photo sai chỉ giống sketch ở một vùng nhỏ?

Khóa trước phép đo trên Ext‑1. Thăm dò cơ chế sau chấm điểm, không đưa nhãn hoặc thống kê tập vào mô hình. Giữ nguyên fixed-prefix zero-data, 14.179 sketch, 17.100 photo, mọi bản trùng và thứ tự chỉ mục. Không sửa thứ hạng, không chấm một phương pháp mới.

**Cơ sở.** Một nhóm nhỏ photo sai lặp lại theo [cặp lớp](burden.md). Mặt khác, [đổi thứ tự chuẩn hóa](angular-results.md) có rất ít tác dụng. Nếu mức tập trung phản ánh cách ảnh tương tác với đối tác cụ thể, cần giữ nguyên một ảnh và kiểm soát độ giống. Kế thừa cách phân rã phép đọc thị giác theo patch trong [Gandelsman và cộng sự, ICLR 2024](https://yossigandelsman.github.io/clip_decomposition/). Chỉ xét đóng góp trực tiếp tại đầu đọc cố định, dùng chính vector ảnh đối diện thay cho hướng text. Không coi vị trí patch sau 11 block tự chú ý là mask vật thể hay vùng nhân quả.

## Đo trên cùng ảnh và cùng mức cosine

Cố định một ảnh x. Áp dụng độc lập khi x là photo và khi x là sketch. Gọi y là một ảnh đối diện đã mã hóa và chuẩn hóa. Với attention $a_{hi}$, value $v_{hi}$, phép chiếu tuyến tính gộp $B_h$ của head h, tính

$$
m_i=\sum_h a_{hi} v_{hi}B_h,\quad
c_i=\frac{m_i^\top y}{\|\sum_k m_k\|},\quad
s=\sum_i c_i,\quad
D=\frac{(\sum_i[c_i]_+)^2}{\sum_i[c_i]_+^2},\quad
N=\sum_i[-c_i]_+.
$$

D là số patch hiệu dụng ủng hộ đối tác, bằng 0 khi không có đóng góp dương. N là tổng độ lớn phần đối nghịch, tính theo đơn vị cosine. Kiểm tra tổng đóng góp khôi phục s gốc cho mọi cặp. Cả hai phép đo dùng cùng thông điệp m, không biến đổi đầu vào hay xóa token.

Với mỗi đối tác đúng lớp, tìm hai đối tác sai lớp liền kề theo cosine ở hai phía, trong toàn bộ các đối tác sai. Chấp nhận khoảng cách mỗi phía tối đa 0,001. Đối chứng chặt hơn dùng 0,0001. Đối chứng rộng chỉ cần có hai phía. Tất cả là phân tích có điều kiện, không suy rộng cho các cặp ngoài phạm vi. Giữ mọi trường hợp hòa với thứ tự ổn định. Dùng nội suy tuyến tính giữa hai đối tác sai để khớp chính xác cosine của đối tác đúng khi so trung bình D và N. Nếu ba điểm bằng nhau, lấy trung bình đều.

## Bác bỏ trước khi viết phương pháp

- Giả thuyết cụ thể cho từng miền là đối tác đúng được nhiều patch ủng hộ hơn và gặp ít tín hiệu đối nghịch hơn. Với mỗi cặp đúng đủ đối chứng, so riêng với từng phía, lấy trung bình hai lần thắng, hòa tính 0,5. Dùng xác suất thắng này làm chỉ tiêu chính, không chọn phía thuận lợi. Dùng hiệu nội suy để đối chiếu dấu và đơn vị.
- Tính trung bình theo ảnh cố định, sau đó theo từng lớp, cuối cùng cho 25 lớp trọng số bằng nhau. Khóa 50.000 lần bootstrap cụm lớp, seed 42, khoảng đồng thời Bonferroni cho 2 miền × 2 chỉ tiêu. Báo độ phủ đối tác và ảnh cố định. Kiểm tra độ nhạy khi cân bằng nguồn của sketch cố định và cân bằng nguồn sketch đối diện trong trường hợp photo cố định.
- Chỉ theo đuổi một chỉ tiêu nếu khoảng đồng thời không chứa 50%, chênh lệch ít nhất 5 điểm phần trăm so với 50%, hiệu nội suy cùng chiều, dấu nhất quán ở các độ rộng và khi cân bằng nguồn. Nếu hướng ngược dự đoán, coi là bác bỏ giả thuyết gốc và cần giải thích riêng. Đây là rào kiểm tra độ lớn tín hiệu, không phải ngưỡng mAP. Không chuyển quy tắc chọn đối chứng thành thuật toán truy hồi.
