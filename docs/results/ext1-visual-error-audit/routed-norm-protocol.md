# Chuẩn hóa độ dài đường truyền từ value đến từng chiều đầu ra

Khóa ứng viên thứ 14. Dùng toàn bộ Sketchy Ext‑1, 14.179 sketch, 17.100 photo, không thay ảnh trùng. Một lượt OpenAI CLIP ViT-B/32 đóng băng, không text, ảnh seen, tinh chỉnh, thống kê tập hoặc đặc trưng ảnh khác. Mỗi ảnh lưu một vector 512 chiều. Dùng đúng cosine và evaluator gốc.

## Giả thuyết

Trong [phân tích theo chiều](axis-protocol.md), xếp theo chuẩn cột của đầu đọc **sau khi đã chiếu value** cho chỉ số tải ở lỗi cao hơn ở tín hiệu phân lớp 0,1323. Hiệu này lớn hơn ở hai hệ tọa độ trực chuẩn đối chứng. Đây là tương quan giữa hệ số khuếch đại và lỗi. Giả thuyết là việc một head dồn cùng khối lượng vào ít patch hơn sẽ làm tăng độ dài đường truyền của những chiều nó chi phối. Việc này có thể khác giữa hình vẽ ít nét và photo nhiều texture. Nếu đúng, bỏ các hệ số độ dài ngay tại từng ảnh có thể giữ lại hướng thông tin tốt hơn khi áp dụng cùng một chuẩn tĩnh.

Kế thừa cách tách độ dài và hướng của [Weight Normalization, NeurIPS 2016](https://arxiv.org/abs/1602.07868). Bài gốc tham số hóa lại trọng số để học. Đối chứng chuyển trực tiếp dùng độ dài 1 và hướng cột cố định của phép chiếu. Phần điều chỉnh ở đây là định nghĩa trọng số hiệu dụng **sau khi xét đường truyền mà ảnh đã chọn** và đặt độ dài bằng một khi suy luận. Không thay đổi tham số CLIP. [SITH](https://arxiv.org/abs/2603.24653) cũng xét toán tử từng head để diễn giải. Không dùng phân rã hay text của SITH. [Đối chứng dịch chuyển trước value](shift.md) ở thử nghiệm cũ tác động lên phổ đầy đủ của một toán tử khác.

## Một cơ chế

Với V là bảng value 12 × 49 × 64, B là toán tử tuyến tính gộp chiếu ra, trừ trung bình kênh, gain rồi chiếu thị giác. B không gồm bước tạo V. Ký hiệu a là attention của head h trên patch i.

$$
W_{hid,j}(x)=a_{hi}(x)B_{hd,j},\quad z_j(x)=\sum_{hid}V_{hid}(x)W_{hid,j}(x)\\
s_j(x)^2=\|W_{:,j}(x)\|^2=\sum_h\|a_h(x)\|^2\|B_{h,:,j}\|^2\\
f(x)=\operatorname{Norm}\big((z_j(x)/s_j(x))_{j=1}^{512}\big).
$$

Đây là góc giữa bảng value và từng cột hiệu dụng, vì chuẩn của toàn bảng là hằng số chung bị loại khi chuẩn hóa cuối. Nếu mọi head có cùng độ tập trung, phép đọc trùng với bản tĩnh sau chuẩn hóa. Nếu thay đổi độ dài cột B dương tùy ý thì đặc trưng không đổi. Kiểm tra hai hệ quả và một trường hợp tính trực tiếp ma trận đầy đủ. Thao tác không có tham số tự do. Chi phí thêm là tổng bình phương attention từng head và phép nhân 12 × 512 cho mỗi ảnh. Chuẩn cột theo từng head có thể tính một lần từ checkpoint.

## Một lần thử và đối chứng

- **routed** là ứng viên duy nhất, dùng độ dài hiệu dụng cả hai phía. **static** dùng chuẩn cột B cố định ở hai phía. **fixed** giữ đầu đọc cũ. **sketch** và **photo** chỉ thay ở một phía, phía kia giữ fixed. Không thay vai trò sau khi biết điểm.
- Đo độ phân tán của tỷ lệ s động trên tĩnh trong từng vector, mức đổi cosine và chênh lệch hiệu quả. Kiểm tra cùng thứ tự toàn bộ truy vấn và photo, kiểm tra từng truy vấn của fixed. Đo đồng thời AP, P@100 và top 10 ảnh nguồn, bootstrap ghép 25 lớp 5.000 lần, seed 42.
- Chỉ giữ routed nếu đạt ít nhất 71,39 mAP và cận dưới 95% lớn hơn 0 khi so với fixed, mốc lịch sử 69,389 và static. Đối chiếu B1 sau chấm. Nếu trượt, loại, không ghép với chuẩn hóa khác và không dò hệ số điều chỉnh.
