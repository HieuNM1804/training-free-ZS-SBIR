# GMP trên phân bố attention của từng ảnh

## Giả thuyết khóa trước phép thử

[Độ lệch hướng](gap.md) chiếm khoảng hai phần ba mức giảm của biên cosine riêng theo lớp khi chuyển từ ảnh nguồn sang sketch. Nhiều patch mô tả cùng một chi tiết có thể kéo vector về một hướng. Đây là một giả thuyết, chưa có bằng chứng sự lặp gây ra sai lệch đã đo. Tách ảnh hưởng của trùng thông tin trong **cùng một ảnh** khỏi số lượng photo trùng của gallery. Luôn giữ đủ 17.100 photo và 14.179 sketch trên Sketchy Ext‑1.

[Murray và Perronnin, CVPR 2014](https://www.cv-foundation.org/openaccess/content_cvpr_2014/papers/Murray_Generalized_Max_Pooling_2014_CVPR_paper.pdf) dùng Generalized Max Pooling (GMP) để cân bằng tích vô hướng với các mô tả cục bộ qua hệ tuyến tính (5)–(6). Mã cũ ở nhánh research/retrieval-democratic-regions dùng Sinkhorn với độ tương tự dương giữa các cửa sổ. Ở đây giữ 49 patch của một lượt CLIP. Không có cửa sổ bổ sung hay Sinkhorn.

## Một thay đổi so với GMP

Gọi $a_{hi}$ là attention của head h ở patch i trong fixed-prefix. $v_{hi}B_h$ là thông điệp qua phép chiếu đầu ra và ánh xạ tuyến tính cuối. Đặt $m_i=\sum_h a_{hi}/12$ và $u_i=\sum_h a_{hi}v_{hi}B_h/m_i$. Do đó $\sum_i m_i u_i$ tái lập chính xác vector gốc trước chuẩn hóa. Dùng cùng đơn vị đo cho mọi đối chứng, $x_i=u_i/\sqrt{\sum_j m_j\|u_j\|^2}$. Gọi X là ma trận 49 hàng $x_i$.

$$
\begin{aligned}
D &= \operatorname{diag}(49m_i)\\
L(f)&=\sum_i 49m_i(x_i^\top f-1)^2+\|f\|^2\\
f&=X^\top\sqrt{D}\left(\sqrt{D}XX^\top\sqrt{D}+I\right)^{-1}\sqrt{D}\mathbf 1\\
z&=f/\|f\|.
\end{aligned}
$$

Thay thước đo đếm ô của GMP bằng khối lượng attention của chính ảnh. Chỉ giải một hệ 49 × 49 có nghiệm đóng. Không tối ưu tham số khi test. Hệ số điều chuẩn 1 tương ứng năng lượng một patch RMS có trọng số trung bình. Bài gốc đề nghị chọn hệ số qua validation. Ở đây cố định một đơn vị trước khi chấm, không dò. Nếu chia một thông điệp thành hai bản sao giữ nguyên tổng khối lượng và đơn vị lưới gốc 49, cả hai vế hệ chuẩn không đổi. Đây là thuộc tính của bộ gộp sau khi tính attention. Không có đảm bảo cho việc sửa ảnh đầu vào.

## Đối chứng và quyết định

- Fixed-prefix giữ nguyên tổng có trọng số. Tái lập từ các thông điệp có điều kiện trên.
- GMP chuẩn dùng $D=I$ với cùng X, cùng điều chuẩn.
- Đối chứng chỉ thay vế phải dùng $X^\top D\mathbf 1$ nhưng giữ ma trận $X^\top X+I$. Tách ảnh hưởng của việc chỉ đổi vector đầu vào từ việc đổi cả toán tử.
- Chỉ GMP dùng D ở cả hai vế là ứng viên. Khóa cosine một vector mỗi ảnh. Không dùng tham chiếu từ ảnh khác, text hay nhãn. Mã hóa trước, đánh giá sau.
- Cần đạt ít nhất 71,39 mAP cùng cận dưới 95% dương so với cả 69,159 zero-data và 69,389 lịch sử. Để quy công cho thay đổi cần vượt cả hai đối chứng GMP theo cùng phép bootstrap 5.000 lần ghép cặp theo lớp, seed 42. Nếu trượt thì bỏ. Không đổi hệ số, không kết hợp với phương pháp khác. Đo lại phân rã biên theo hướng nếu qua ngưỡng.
