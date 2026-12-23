# Tín hiệu nào ở đầu đọc cuối lệch hướng?

## Mục đích trước khi đo

Dùng các hạng gốc trên Sketchy Ext‑1. Làm rõ [độ lệch hướng lặp lại ở các nhóm nguồn khác nhau](disjoint.md) đến từ phần thông tin đồng đều trên toàn ảnh, sự ưu tiên vị trí chung giữa các head hay sự khác biệt riêng của từng head. Không can thiệp mô hình, không phân loại mỗi head theo điểm của test.

[Wang và cộng sự](https://arxiv.org/pdf/2203.05962) tách ma trận chú ý thành thành phần đều và phần dư khi phân tích hiện tượng làm trơn của ViT. [Gandelsman và cộng sự](https://arxiv.org/abs/2310.05916) phân rã đóng góp tuyến tính của patch và head trong CLIP. Kế thừa hai quan sát đó, xét riêng đường đi qua đầu đọc fixed-prefix với duy nhất 49 patch.

$$
\begin{aligned}
a_{hi} &= \tfrac1{49} + (\bar a_i-\tfrac1{49}) + (a_{hi}-\bar a_i),\quad \bar a_i=\tfrac1{12}\sum_h a_{hi}\\
z &= \sum_{hi} a_{hi}v_{hi}B_h=U+S+H,\qquad f=z/\|z\|.
\end{aligned}
$$

Phần U đọc mọi vị trí bằng nhau, S là điều chỉnh do bản đồ chung và H là điều chỉnh riêng của head. B là các khối của phép chiếu tuyến tính đã gồm trừ trung bình đầu ra, gain và phép chiếu thị giác. Giữ mẫu số của vector gốc. Đây là cách ghi sổ tín hiệu của baseline, không ghép ba điểm số. H có thể còn chứa các tương tác giữa nội dung và vị trí. U chứa thông tin chọn lọc từ các block trước.

## Đích và điều kiện suy luận

1. Phân rã riêng bên truy vấn của biên hướng vào U, S và H ở [hai nửa nguồn](disjoint-protocol.md). Chia mỗi trung bình thành phần đã định tâm cho chuẩn của **toàn bộ** trung bình lớp đã định tâm. Nhân tích vô hướng với tương phản photo lớp đúng trừ lớp khác của nhóm E, gồm 14.600 photo ngoài danh sách nguồn. Nhân tiếp với trung bình hai độ dài tâm lớp như [cách tính ban đầu](gap.md). Phần đóng góp của mỗi nhánh cộng lại phải đúng bằng chênh lệch do hướng, gồm cả 5.000 mẫu bootstrap.
2. Trên tất cả 17.100 photo gồm cả nguồn gốc và bản trùng, phân rã từng biên của thứ hạng gốc thành chín tương tác. Tính tỷ trọng của từng phần khi nằm ở phía truy vấn, giữ nguyên photo. Đối chiếu tỷ trọng trong biên cosine sai trừ đúng có trọng số mất AP với tỷ trọng trong biên phân lớp. Báo thêm giá trị khi phần đó nằm phía photo.
3. Chỉ coi một phần là mục tiêu có bằng chứng để giảm nếu phần đó làm giảm biên hướng và chiếm tỷ trọng trong lỗi cao hơn trong tín hiệu lớp, đồng thời hai khoảng tin cậy có dấu phù hợp. Tính khoảng 95% ghép cặp theo 25 lớp, 5.000 lần, seed 42. Với ba thành phần, báo thêm các cận bảo thủ đồng thời cho sáu kiểm tra chính bằng hiệu chỉnh Bonferroni. Nếu không phần nào đạt, không xóa thành phần chỉ vì biên độ lớn.
4. Không chọn photo hoặc lớp để sửa. Không suy ra tác dụng can thiệp từ mức đóng góp. Chỉ tính dữ liệu tổng hợp sau khi trích đặc trưng từng ảnh xong.
