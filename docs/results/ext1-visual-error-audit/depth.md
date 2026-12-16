# Từ kết quả âm đến một phép thử khác ở tầng biểu diễn

## Quan sát trước khi lập trình phép can thiệp

Ba hướng trong [vòng đầu](mvp.md) đều bị loại. Ở đây quan sát các đường truyền của CLIP gốc. Không dùng lại phép chiếu độ phủ, trục hiệp phương sai hay trường đối sánh cục bộ.

Trên ảnh RGB gốc sau bước resize chuẩn, một patch được tính là lặp nếu nó có màu không đổi trong cả ô 32 × 32 và ít nhất một ô khác trùng chính xác cả ba kênh. Mỗi vị trí xuất hiện đúng một lần trong encoder. Đo trung bình xác suất attention của các patch còn lại đến tập ô lặp ở mỗi block. Các hàng softmax vẫn chứa CLS và đủ 49 patch.

| Đại lượng | Sketch | Photo |
|---|---:|---:|
| Phần vị trí có nội dung phẳng lặp | 65,20% | 6,80% |
| Attention từ ô còn lại tới ô lặp, trung bình block 1–11 | 16,43% | 1,83% |
| Cùng đại lượng tại block 11 | 33,84% | 2,08% |
| Khối lượng attention fixed-prefix tới ô lặp ở phép đọc cuối | 30,10% | 2,05% |

Một photo toàn phẳng không có hàng truy vấn phù hợp cho thống kê đầu vào của block và vẫn được chấm đầy đủ. Block 12 bản gốc không cung cấp value đầu vào cho fixed-prefix. Block 11 là lần ghi patch cuối cùng còn đi tới bộ đọc đó.

So sánh 2.191 cặp bản vẽ cùng ảnh nguồn và cùng số ô lặp, lấy trọng số đều cho 1.388 nguồn. Bản đọc ô lặp nhiều hơn ở block 11 có AP thấp hơn 9,70 điểm [−12,72, −6,96]. Nửa độ rộng đồng thời của 11 khoảng từ bootstrap cụm lớp, dùng sai lệch tuyệt đối lớn nhất, là 3,16. Trong 795 cặp mà hướng khác biệt của block 11 ngược với phép đọc cuối, mức chênh AP vẫn là −7,01 [−10,51, −3,22]. Nếu yêu cầu cả chênh lệch độ phủ cũng ngược chiều, còn 523 cặp với ΔAP −3,25 [−7,50, 1,31]. Không khẳng định hiệu ứng nhân quả. Các cặp này có cùng số ô lặp nên bản thân phép so sánh không đo tác dụng của việc thay đổi số lần lặp.

## Phép thử khóa trước khi chấm

[Lin và cộng sự](https://openaccess.thecvf.com/content/CVPR2023/papers/Lin_Zero-Shot_Everything_Sketch-Based_Image_Retrieval_and_in_Explainable_Style_CVPR_2023_paper.pdf) đã nêu vấn đề token trống và học tokenizer. [ToMe](https://arxiv.org/pdf/2210.09461) cộng log kích thước khi gộp token để giữ ảnh hưởng của các bản sao. Phép thử ở đây cho mỗi nhóm patch bằng nhau một đơn vị khối lượng tiên nghiệm, để tính lặp không tự thân làm tăng ảnh hưởng. Các vị trí và value riêng vẫn còn đủ. Phép hiệu chỉnh theo số lần lặp tự nó có tiền lệ, đóng góp cần chứng minh là tác động đặc thù của lần ghi cuối lên retrieval khác miền.

$$
\begin{aligned}
n_j&=\text{số ô cùng màu phẳng với ô }j\text{ trong ảnh, hoặc 1 nếu ô có biến thiên hay là CLS}\\
a_{ij}^{h}&=\operatorname{softmax}_j(q_i^h k_j^{h\top}/8-\log n_j)\\
o_i^h&=\sum_j a_{ij}^h v_j^h .
\end{aligned}
$$

Nếu một nhóm có logit bằng nhau, tổng khối lượng chưa chuẩn hóa của nhóm bằng của một ô. Với vị trí khác nhau, nó bằng trung bình các số mũ của logit. Không giả định các token đã qua 10 block giống nhau. Không xóa hay gộp ảnh trong gallery.

Áp dụng đúng một lần ở self-attention của block 11 cho cả sketch và photo. Không thay đổi đầu vào RGB, vị trí, residual, MLP hay phép đọc fixed-prefix. Không siêu tham số. Mỗi ảnh chỉ dùng thống kê của nó. Chấm cả Ext‑1, giữ ngưỡng 71,39 và cận bootstrap dương với cả hai mốc. Nếu trượt, dừng ngay. Nếu qua, đối chứng riêng bằng cách hoán vị số lặp giữa các vị trí trong ảnh, rồi kiểm tra chênh lệch mAP và hiệu ứng trên các cặp đồng nguồn đã cố định.

## Kết quả phép can thiệp

**Loại.** Cấu hình này đạt 68,173 mAP và 76,058 P@100. Chênh lệch so với fixed-prefix zero-data là −0,986 [−1,436, −0,487] điểm. Chênh lệch so với chỉ mục 69,389 là −1,216 [−4,348, +2,008]. Chỉ 3/25 lớp có chênh AP dương so với zero-data.

Đã kiểm tra phép cộng log trọng số bằng phép chia xác suất đã chuẩn hóa rồi chuẩn hóa lại. Cả 14.179 sketch và 5.507 photo có vị trí lặp. 11.593 photo còn lại khớp đầu ra gốc. Cosine giữa vector trước và sau can thiệp đạt trung bình 0,97969 với sketch và 0,99975 với photo. Không có ảnh nào bị lọc.

Điều này bác bỏ cách hiệu chỉnh theo số ô cùng màu tại block 11. Hai ô trùng màu đầu vào vẫn có thể lưu ngữ cảnh khác nhau sau mười block. Tương quan ở block 11 không đủ để kết luận các thông điệp đó có hại. Chưa chứng minh chúng hữu ích hay yếu tố nào đã tạo ra tương quan.

Chạy lại phép kiểm tra từ bảng số đã lưu bằng lệnh dưới đây.

~~~powershell
python -m experiments.ext1_visual_error_audit.mvp.gate multiplicity
~~~
