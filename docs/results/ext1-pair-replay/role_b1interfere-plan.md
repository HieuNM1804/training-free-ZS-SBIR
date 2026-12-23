# Một tên nổi bật sau khi loại thay đổi do cách gọi miền?

22/12/2026 · `research/b1-role-interference` · Nền `4922e206` · Chỉ Ext‑1 phát triển. 14.179 sketch, 17.100 photo giữ trùng. CLIP B/32 khóa, một lượt ảnh RGB tiêu chuẩn. Hai bảng văn bản D, F của 601 tên Open Images đã có ở B1. Từng ảnh xử lý độc lập, không lấy mẫu ảnh khác, không điều chỉnh prompt, màu hoặc điểm. Đối chiếu B1 gốc k=601, β=30, W₀, B1 × W₀ và z với ghi chú tài nguyên.

## Căn cứ và điểm có thể sai

Giữ p của B1 và thay bộ đọc photo làm tăng 3,008 mAP nhưng thêm 448 truy vấn rỗng trong top 200. [Tách thứ tự](role_b1spectrum.md) cho thấy tương tác lớn nhất giữa thứ tự tên sketch và mức phản ứng photo. [Kiểm tra độ dài](role_b1shape.txt) cho thấy độ lớn tổng thể của đáp ứng có thể đẩy thêm 675 truy vấn ra khỏi top 200. Mặt khác [mẫu câu đúng miền có ích trên sketch](role_span.md) khi dùng từ điển z. Chưa biết độ nổi bật của tên **sau khi trừ phần đổi câu riêng của ảnh** còn mang tín hiệu đủ mạnh hay không. Nếu chủ yếu là vai trò văn bản kích hoạt thông tin có ích ở sketch, phép khử có thể gây hại.

Dùng mô hình so sánh giả thuyết có thành phần nhiễu có cấu trúc của [Scharf và Friedlander, 1994](https://www.mssc.mu.edu/~daniel/mscs6960/spring2010/ScharfFriedlanderTSP94.pdf), chia sẻ một biến tên ẩn như [Johnson và cộng sự, ICLR 2023](https://arxiv.org/abs/2210.01883). [Sun và cộng sự](https://arxiv.org/abs/2403.01427) đã chuẩn hóa logit trong chưng cất. [Sain và cộng sự](https://arxiv.org/abs/2303.13440) học prompt cho SBIR. Không nhận các kỹ thuật này là mới. Điểm đề xuất là mô hình hóa thay đổi logit theo vai trò câu **trong chính ảnh đang xét** làm biến nhiễu chung cho 601 phép thử, với hiệu chỉnh theo từng tên khi chính tên đó cũng có thể giải thích hướng nhiễu. Chưa xác nhận ưu tiên công bố.

## Một phép mã hóa cho cả hai miền

Với n=601, x là CLS của một ảnh, đặt y=Dx, v=(D−F)x. Với từng tên i, so mô hình nền y=a1+bv+ε với mô hình có thêm c eᵢ, c≥0. Giả sử tạm ε có phương sai chung chưa biết và phân bố Gauss độc lập giữa tên khi đã cố định v. Không có bước học. Gọi P là chiếu lên phần bù của span(1,v). Tỷ lệ giảm tổng bình phương phần dư và độ mạnh bằng chứng là

$$
R_i=\frac{[(Py)_i]_+^2}{P_{ii}\|Py\|^2},\qquad
L_i=-\frac n2\log(1-R_i),\qquad
h(x)=\operatorname{softmax}(L),\qquad
s(x,g)=h(x)^\top h(g).
$$

Cùng kết quả khi thay y bằng Fx hoặc cộng bất cứ tổ hợp của 1 và v, nhân y với số dương. Không cần chọn nhiệt độ. Không cần biết ảnh là sketch hay photo. Chi phí ngoài CLIP là hai phép nhân 601×512 và O(n) trên từng ảnh, lưu 601 số một lần. Giả định Gauss độc lập khó đúng vì n>512 và hai chỉ số cùng lấy từ một ảnh. Đây là hàm bằng chứng theo mô hình giả định, không diễn giải như xác suất lỗi được hiệu chuẩn. Nếu v hằng thì bỏ cột này. Nếu không còn phương sai, mọi tên có bằng chứng như nhau. Nếu một tên nằm trong không gian nhiễu thì bằng chứng tăng thêm bằng 0.

## Đối chứng và ngưỡng

Kiểm tra bằng nghiệm riêng cho từng tên trên tensor nhỏ và đẳng thức bất biến. Giữ cùng phép thử nhưng chỉ loại hằng với y đúng vai trò, rồi chỉ loại hằng với y trung bình hai vai trò. Đối chứng âm dùng hoán vị cố định seed 42 chung cho hai miền ở v, giữ y là trung bình và giữ chuẩn v. Đo ảnh hưởng của từng phía bằng cách chỉ thay một phía so với phép thử trên câu đúng vai trò. Không chọn nhánh thay một phía. Dự báo thận trọng là nếu phần phụ thuộc câu chủ yếu gây nhiễu, khử đúng v sẽ tốt hơn cả hai đối chứng đúng vai trò và hoán vị, giảm số truy vấn không có ảnh đúng trong 200 hạng đầu so với W₀.

Loại nếu dưới 76,168 mAP@all trên Ext‑1 (cao hơn B1 × W₀ cùng tập 1,5), nếu CI95 ghép cụm lớp của chênh này chứa 0 hay nếu không cải thiện so với W₀ và các đối chứng cơ chế. Kiểm tra thêm @200 và độ nhạy với việc làm tròn khi phân bố quá nhọn. Bảng phụ dùng số thực double để phát hiện hòa, giữ điểm và evaluator float32 chính thức để quyết định. Báo chênh so B1, yêu cầu ít nhất 4 điểm. Bootstrap 25 lớp 5.000 lần seed 42, giữ gallery cố định. Tiêu chí cơ chế tốt hơn đối chứng cần khoảng dương cả hai độ sâu. Không thay nhiệt độ hoặc cứu bằng một hệ số.
