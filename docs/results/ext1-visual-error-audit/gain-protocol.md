# Một thành phần dọc hướng bias thay đổi thứ tự theo lớp đến mức nào?

Phân tích sau [thử nghiệm 18](affine-results.md), trước khi đo các năng lượng dưới đây. Chỉ dùng các vector Ext‑1 và điểm đã khóa. Không tạo mới vector truy hồi, điểm dùng để xếp hạng hay điều kiện chọn ứng viên.

## Phân biệt thay đổi chung ở đầu ra với thay đổi chung ở đầu vào

Gọi $d_r(c,i,j)$ là thay đổi của chênh lệch cosine giữa hai photo sai i, j khi chuyển từ phép đọc cũ sang mới. Tính trung bình đều theo nguồn sketch trong nửa r của lớp c. Đo trên 62.261 cặp cùng lớp đã ghép ở [phân tích trước](individual.md). Mỗi cặp có 24 lớp truy vấn hợp lệ. Mỗi lớp có hai nửa, mỗi nửa 50 nguồn tách biệt theo chỉ số. Ký hiệu $u_r$ là trung bình d trên 24 lớp.

$$
E_0=\mathbb E_{i,j}[u_1u_2],\qquad
E_1=\mathbb E_{i,j,c}[(d_1-u_1)(d_2-u_2)]\\
E_0+E_1=\mathbb E_{i,j,c}[d_1d_2].
$$

Lấy trung bình cặp trong lớp photo rồi lấy đều 25 lớp. Nếu vector thay đổi **ở đầu ra** giống nhau cho mọi sketch thì $E_1=0$. Nếu thêm cùng vector ở đầu vào bộ đọc phi tuyến thì đầu ra vẫn có thể phụ thuộc ảnh. Đồng thời tính thay đổi H của [bất đồng riêng từng lớp với ảnh nguồn](paths-geometry-protocol.md). H giảm nếu tín hiệu thứ tự lặp lại ở sketch gần với tín hiệu ở truy vấn bằng ảnh nguồn hơn. Không suy ra mức tăng AP từ E hay H.

| Phép so sánh trên sketch | Trước | Sau | Photo cố định |
|---|---|---|---|
| Trả phần dọc B của U | Vuông góc B | U | U |
| Trả Z khi chỉ đọc đều | B00 | U | U |
| Trả Z khi giữ attention | B11 | 111 | 111 |
| Thêm đúng hằng số B | 000 | B00 | 111 |

Đối chứng cuối dùng đúng một vector chung trước đầu đọc. Cường độ khác phần dọc của U, nên chỉ dùng kiểm tra khả năng xuất hiện thay đổi theo lớp. Không coi đây là phép thay thế hệ số mỗi ảnh bằng trung bình. Không dùng nhãn hay vector của truy vấn khác để tính đặc trưng của một ảnh.

Bốn phép so sánh, mỗi phép đo $E_1$, $E_1-E_0$ và thay đổi H. Dùng 50.000 bootstrap theo lớp photo, seed 42 và Bonferroni đồng thời 95% cho 12 khoảng. Chỉ bác bỏ mô tả bằng một thay đổi chung ở đầu ra khi cận dưới của $E_1$ dương. Chỉ kết luận phần thay đổi theo lớp lớn hơn khi cận dưới của $E_1-E_0$ dương. Đối chiếu các cosine ảnh nguồn với bản ghi trước. Kiểm tra H của 111 với phép đo gốc.
