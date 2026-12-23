# Thử nghiệm 18 · Phép chiếu thông điệp không phụ thuộc độ ưu tiên nguồn và mức bias

Khóa trước khi tính đặc trưng hoặc chấm điểm mới. Nhánh research/affine-invariant-write. Phát triển chỉ trên Ext‑1, OpenAI CLIP ViT‑B/32 đóng băng. Mỗi ảnh đi qua mạng một lần, không gradient, không augmentation, không text, không dữ liệu bổ sung, không tham chiếu ảnh khác hoặc thống kê gallery. Giữ nguyên mọi chỉ số. Một vector 512 chiều, một cosine và evaluator cũ.

## Tại sao thử cách này?

[Phép tách nguồn](broadcast-results.md) cho thấy khi ưu tiên CLS vượt mức chia đều, sketch mất 1,211 điểm mAP. Trong phần đọc đều, hướng phụ thuộc trạng thái ảnh Z và hằng số B gần ngược chiều nhau với cosine −0,911 trên sketch và −0,883 trên photo. Giữ Z quan trọng hơn ở sketch nhưng mức này chưa cho biết thông tin nhận dạng có nằm **dọc theo B** hay theo phần còn lại. Nếu chênh lệch chỉ do cường độ bù bias thì loại trục đó có thể làm mất tín hiệu quan trọng.

[Oh và cộng sự, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/file/67c15da4a9340140c60783d9a175fd3f-Paper-Conference.pdf) chiếu cập nhật residual vuông góc với đầu vào của chính nó. Ở đây dùng ý tưởng chiếu trực giao trong một không gian khác, tính trực tiếp từ tham số đóng băng và các nguồn value của một ảnh. [Wang và cộng sự, ICLR 2022](https://arxiv.org/abs/2203.05962) tách thành phần trung bình và phần biến thiên trên token. Giữ đầu đọc fixed-prefix. Không dùng huấn luyện của các công trình trên.

## Một phép chiếu duy nhất

Với $x_j$ tại đầu block 11, lập bảng T gồm 50 hàng value đã chiếu, bao gồm CLS. Ký hiệu o là chỉ số phép chiếu đầu ra. B là ảnh của điểm 0 qua chuỗi phép biến đổi affine, kể cả bias $\beta$ của LayerNorm. Đặt $\mathcal H=\{\mathbf 1u^\top:u^\top B=0\}$.

$$
T_j=W_o(W_v\,\mathrm{LN}_1(x_j)+b_v)+b_o,\quad B=W_o(W_v\beta+b_v)+b_o\\
\Pi_{\mathcal H}(T)=\arg\min_{S\in\mathcal H}\|T-S\|_F^2=\mathbf1u^\top,\quad u=(I-BB^\top/\|B\|^2)\bar T\\
Y_i=x_i+u+\mathrm{MLP}_{11}(\mathrm{LN}_2(x_i+A_i)),\qquad i=1,\ldots,49\\
s(q,g)=F_{\rm fixed}(Y(q))^\top F_{\rm fixed}(Y(g)).
$$

A là attention gốc. Phép chiếu là nghiệm duy nhất vì bình phương sai số tách thành phần quanh trung bình và $50\|u-\bar T\|^2$. Thông điệp trực tiếp không đổi nếu hoán vị nguồn hoặc cộng bội bất kỳ của B vào từng hàng T. Đường qua MLP và các tầng trước vẫn có thể phụ thuộc cả hai yếu tố. Không tuyên bố toàn bộ CLIP bất biến. Áp dụng cùng công thức ở cả hai miền. Không có tham số cần chọn. Chi phí thêm có thể thực hiện bằng một phép trung bình và một phép chiếu value trên vector trung bình, cùng một tích vô hướng với B đã tính trước.

## Đối chứng và quy tắc loại

- Mốc CLIP với fixed-prefix gốc và phép đọc đều U đã chấm. Kiểm tra vector cho cả hai mốc tại mọi ảnh. Ứng viên duy nhất là phép chiếu lên $\mathcal H$ ở cả hai miền. Tái lập quy tắc Ortho-F của Oh tại attention 11 trước MLP với epsilon $10^{-6}$, giữ nguyên phần còn lại và không huấn luyện. Đây là đối chứng một vị trí áp dụng công thức của bài gốc lên CLIP đóng băng.
- Tách hai điều kiện xác định không gian. Chỉ yêu cầu thông điệp chung cho mọi nguồn cho U. Chỉ bỏ trục B khỏi thông điệp trực tiếp gốc $A_i$ giữ nguyên cách chọn nguồn. Giữ riêng hình chiếu của U dọc trục B để đo thông tin một chiều. Đổi từ U sang ứng viên chỉ ở sketch hay chỉ ở photo nhằm phân tích hai miền. Không chọn lại đối chứng.
- Kiểm tra phép chiếu lặp hai lần, vuông góc, khôi phục U từ hai thành phần, bất biến của thông điệp trực tiếp trên bảng đã biến đổi đại số, và một ảnh khi xử lý một mình. Báo tỷ lệ năng lượng U dọc B, cosine sau đầu đọc, AP, P@100 và top 10 ảnh nguồn.
- Giữ chỉ khi đạt 71,39 mAP và cận dưới 95% dương so với fixed-prefix zero-data, mốc lịch sử 69,389, U, chỉ bỏ trục B và Ortho-F. Dùng bootstrap ghép cặp theo 25 lớp, 5.000 lượt, seed 42. B1 chỉ để đối chiếu. Phân tích tác động thay U bằng phép chiếu ở sketch, ở photo, hiệu hai miền và tương tác dùng 50.000 bootstrap lớp với Bonferroni cho bốn khoảng. Không dò tầng, chuẩn hay trọng số nếu không qua.
