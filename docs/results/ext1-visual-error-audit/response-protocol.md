# Một ảnh riêng lẻ có cho biết nó dễ gây nhầm lẫn hay không?

Khóa trước khi tính chỉ số. Đây là chẩn đoán trên fixed-prefix zero-data ở Sketchy Ext‑1, không đưa thông tin truy vấn, gallery hay nhãn vào chỉ số của từng photo. Chỉ sau khi có chỉ số mới dùng [bản ghi chi phí AP](cohort.md) để so sánh. Giữ nguyên 17.100 hàng photo kể cả bản trùng và 14.179 truy vấn.

## Đáp ứng của đầu đọc

Nghiên cứu [Querybank Normalisation](https://arxiv.org/abs/2112.12777), [NeighborRetr](https://arxiv.org/abs/2503.10526) và [Dual Bank Sinkhorn](https://arxiv.org/abs/2508.02538) đặt vấn đề một số kết quả liên tục đứng cao. [IsoCLIP](https://arxiv.org/abs/2603.19862) chỉ ra vai trò của phép chiếu. Điểm cần kiểm tra ở đây là có thể bắt gặp hiện tượng này từ một photo và toán tử cố định mà không cần ước lượng phân bố truy vấn hay không.

B là ma trận 768 × 512 tính từ CLIP sau khi đã tạo các value theo head, đúng quy ước của [phân tích trục](coordinates.md). Gọi g là vector photo đơn vị. Với đầu vào lý thuyết có trung bình 0 và hiệp phương sai đơn vị đi qua B, phương sai tích vô hướng với g trước khi chuẩn hóa đầu ra là

$$
R(g)=\|B g\|^2,\qquad R_d(g)=\sum_j \|B_{:,j}\|^2 g_j^2.
$$

R bất biến dưới phép đổi trục đầu ra đồng thời. Đối chứng đường chéo $R_d$ bỏ tương quan giữa các cột và phụ thuộc trục. Không sinh ảnh, không lấy mẫu đầu vào ngẫu nhiên. Đây là mô hình tham chiếu hình học. Chưa có giả định rằng các sketch thật là nhiễu đẳng hướng. Kiểm tra công thức trên hai T4 bằng hai phép nhân theo thứ tự khác nhau.

## Ảnh nào chịu lỗi?

Dùng lượng lỗi mỗi hàng photo từ [phân bổ đã khóa](burden.md). Cho mỗi lớp truy vấn một trọng số như nhau, và trung bình theo nguồn trước khi cộng. Với từng photo, N là chi phí khi sai lớp, lấy trung bình 24 lớp khác. P là chi phí bị bỏ sót khi đúng lớp. N và P là hai cách quy lỗi, không cộng chúng thành AP. Đối chiếu thứ tự trong từng lớp photo để tránh số ảnh khác nhau giữa lớp.

- Ghép các photo trong cùng lớp theo hai đặc điểm đã quan sát được trước khi có nhãn liên quan đến lỗi. Một là chuẩn đầu ra trước khi chuẩn hóa của fixed-prefix, hai là tổng sai phân pixel của 49 ô. Dùng hạng giữa khi hòa, chia mười nhóm cho mỗi đặc điểm. Xét mọi cặp không thứ tự rơi vào cùng ô trong lưới 10 × 10, trừ đúng cặp một hàng với chính nó. Các ảnh khác hàng có nội dung trùng giữ nguyên. Khi tính tỷ lệ thắng, mỗi cặp có trọng số bằng nhau trong lớp. Mỗi lớp có trọng số bằng nhau ở bước cuối. Báo độ phủ, mức sai khác đặc điểm, đối chứng không ghép và ghép lưới 5 × 5.
- Đo $T_N$ bằng trung bình dấu tích của chênh lệch R và chênh lệch N. Hòa tính 0. Tương tự $T_P$ cho P. Dấu dương của $T_N$ nghĩa là ảnh có đáp ứng lớn thường tạo nhiều lỗi hơn khi là ảnh sai. Dấu âm của $T_P$ nghĩa là ảnh đó cũng dễ tìm khi cần. Đo $T_N+T_P$ để kiểm tra mức đồng thuận với lỗi âm có vượt mức đồng thuận với lợi ích đúng lớp hay không. Đây là tổng hai hệ số thứ tự có cùng thang đo, không phải đại lượng thay đổi mAP.
- Chỉ tiêu chính là ba số trên cho R và đối chứng đường chéo, sáu khoảng đồng thời Bonferroni 95% trên 50.000 bootstrap 25 lớp photo, seed 42. Mỗi lượt lấy nguyên cụm photo của lớp, không xem hàng trăm nghìn cặp là độc lập. Cố định truy vấn ở đây. Đối chiếu thêm N trên hai nửa lớp truy vấn khác nhau, dùng cùng phép chia ngẫu nhiên seed 42 sau khi loại lớp đúng của từng photo. Không đưa phân chia hoặc thứ hạng vào thuật toán.
- Chỉ theo đuổi tín hiệu nếu cận dưới của $T_N$ và $T_N+T_P$ đều dương, $T_N$ đạt 0,10 (ít nhất 55% thắng khi hòa chia đôi) và hai nửa N cùng dương. Nếu cả hai tín hiệu đạt điều kiện, ưu tiên R do bất biến theo hệ tọa độ. Nếu không đạt, không đề xuất giảm độ tin cậy toàn ảnh từ đại lượng này. Không dùng các phép đo để điều chỉnh thứ hạng.
