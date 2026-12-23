# Chỉ giữ moment bậc hai theo vị trí ở phía sketch

Khóa phép thử thứ 13 trước khi viết mã. Dùng Ext‑1 phát triển. Phần phân tích [đối sánh cùng cosine](support-protocol.md) cho thấy khi cố định sketch, photo đúng thường khớp tập trung hơn và có tín hiệu trái dấu lớn hơn photo sai gần bằng điểm. Phép [đối chiếu nét cùng nguồn](support-ink-protocol.md) cho thấy riêng chênh lệch tổng bình phương đóng góp gắn với nét của bản vẽ tốt hơn nét của bản khác khoảng 0,000129, trong khi tổng có dấu chưa tách được hai mask. Chưa có bằng chứng tương đương về độ tập trung khi cố định photo. Đây là cơ sở thử **một** thay đổi bất đối xứng. Không nhìn mask hoặc đối tác khác khi trích xuất đặc trưng.

## Cơ chế và nguồn

[Lin, RoyChowdhury và Maji, ICCV 2015](https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Lin_Bilinear_CNN_Models_ICCV_2015_paper.html) cộng các tích ngoài cùng vị trí. Tái lập phép gộp và [chuẩn hóa căn bậc hai có dấu rồi L2](https://arxiv.org/pdf/1504.07889) trên thông điệp của CLIP, không tái lập phần huấn luyện CNN hay bộ phân loại. Kế thừa cách tách thông điệp trực tiếp của [Gandelsman và cộng sự, ICLR 2024](https://yossigandelsman.github.io/clip_decomposition/). Điều chỉnh cho SBIR là **chọn phía đặt tổng theo vị trí trước hoặc sau tích ngoài**, dựa trên khác biệt khi đối chiếu hai miền. Bản dùng moment thô cho phép kiểm tra chính xác hệ quả theo bình phương cosine cục bộ.

$$
m_i(x)=\sum_h a_{hi}(x)v_{hi}(x)B_h,\qquad f(x)=\operatorname{Norm}\sum_i m_i(x)\\
Q(x)=\frac{\sum_i m_i(x)m_i(x)^\top}{\|\sum_i m_i(x)m_i(x)^\top\|_F},\qquad G(x)=f(x)f(x)^\top\\
S(q,g)=\langle Q(q), G(g)\rangle_F=\frac{\sum_i(m_i(q)^\top f(g))^2}{\|\sum_i m_i(q)m_i(q)^\top\|_F}.
$$

Với G ở cả hai phía, tử số có cả các tích chéo giữa vị trí của sketch. Thay G bằng Q riêng ở sketch loại toàn bộ tích chéo đó. Một vùng khớp mạnh với photo có thể vượt nhiều vùng khớp yếu cho cùng tổng. Rủi ro là đóng góp âm mạnh cũng được bình phương, hoặc nhiều vùng yếu cùng mang ngữ nghĩa hữu ích. Không có nhiệt độ, số lượng vùng chọn hay tham số học. Không trộn với điểm cosine. Ảnh photo lưu một vector 512 chiều. Sketch lưu tối đa 49 vector 512 chiều, cho phép tính trực tiếp 49 tích vô hướng mỗi cặp và một chuẩn chỉ phụ thuộc sketch. Không cần dựng vector 512² cho ứng viên.

## Thử một lần

- **sketch** là ứng viên duy nhất, Q cho sketch và G cho photo.
- **symmetric** dùng Q cả hai phía, **photo** đảo hướng, **global** dùng G cả hai. **fixed** giữ nguyên cosine có dấu của baseline. Kiểm tra đại số trên một phần đầu vào bằng tính tích Frobenius trực tiếp.
- **published** dùng mô tả B-CNN đối xứng có căn bậc hai có dấu rồi L2. **published_sketch** dùng cùng căn và L2 nhưng giữ photo ở dạng tích ngoài của vector toàn ảnh. Hai cặp so sánh này tách tác dụng của bất đối xứng khỏi tác dụng chuẩn hóa. Mọi đối chứng đều dùng cùng CLIP và cosine giữa các mô tả đã chuẩn hóa. Các phép so sánh theo lớp và theo nguồn thực hiện sau khi đã có điểm.
- Giữ toàn bộ 14.179 truy vấn và 17.100 photo Sketchy Ext‑1, kể cả những hàng trùng, dùng evaluator gốc. Bootstrap ghép cặp 5.000 lần theo 25 lớp, seed 42. Chỉ giữ nếu sketch đạt ít nhất 71,39 mAP và cận dưới 95% lớn hơn 0 khi trừ từng mốc fixed, 69,389 lịch sử, global, symmetric, published. Cần hơn photo để ủng hộ chiều chọn. Báo B1 sau chấm. Nếu trượt, không tinh chỉnh số mũ, đổi sang một đối chứng, thêm nhánh hay dùng kết quả này để xếp hạng lại.
