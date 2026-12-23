# Thử nghiệm 19 · Đảo chiều tương tác giữa CLS và patch

Khóa trước khi viết mã và chấm ứng viên. Nhánh research/repelling-cls-edge. Chỉ Sketchy Ext‑1, OpenAI CLIP ViT‑B/32 đóng băng, không gradient, không text, không TTA, không ảnh seen hay thống kê ngoài ảnh khi mã hóa. Giữ đủ 14.179 sketch và 17.100 photo gồm mọi chỉ số trùng. Mỗi ảnh một lượt mạng, một vector 512 chiều, cosine, cùng evaluator.

## Một cơ chế

[Phép đo qua nguồn](sign.md) cho thấy ở phép chiếu value của block 11, phần phân biệt lớp của hai token cùng loại có sự đồng thuận dương giữa các miền, trong khi CLS và patch khác miền có tương quan âm. [Phần ưu tiên CLS](broadcast-results.md) có tác động âm rõ ở sketch. Đây là lý do kiểm tra một quy tắc truyền có dấu. Chưa biết tác động trực tiếp lên thứ hạng vì r đã trừ trung bình, còn attention hoạt động với từng ảnh và head.

[ACMP, ICLR 2023](https://arxiv.org/abs/2206.05437) dùng tương tác hút và đẩy trên chênh lệch vector ở phương trình (4). [SignGT](https://arxiv.org/abs/2310.11025) đã xét attention có dấu trên đồ thị. Chuyển riêng phép truyền tương đối của ACMP sang attention đóng băng, lấy vai trò token để xác định dấu. Không học hệ số cạnh, không tích phân động lực nhiều bước. Giữ đầu đọc fixed-prefix. Không tự nhận phát minh phép truyền có dấu.

Với mỗi head ở block 11, xét 49 patch nhận i, nguồn 0 là CLS. Dùng attention a và value v gốc của head, kể cả bias. Với $s_0=-1$ và $s_j=1$ khi $j>0$, thay duy nhất phép tổng hợp tại patch nhận bằng

$$
m_i=v_i+\sum_{j=0}^{49} a_{ij}s_j(v_j-v_i)\\
=\sum_j a_{ij}v_j+2a_{i0}(v_i-v_0)\\
Y_i=x_i+W_o[m_i]_h+b_o,\quad F_i=Y_i+\mathrm{MLP}_{11}(\mathrm{LN}_2(Y_i)).
$$

Mỗi head nhìn CLS qua điểm phản chiếu $2v_i-v_0$. Hệ số 2 do phản chiếu qua điểm nhận. Không có tham số để dò. Khi cộng cùng một vector vào mọi value trong head, m thay đổi đúng bằng vector đó. Nếu mọi value bằng nhau, phép thay thế giữ nguyên đầu ra. Không sửa hàng đích CLS. Trạng thái patch mới đi qua cả residual và MLP. Cùng công thức ở sketch và photo. Chi phí thêm sau khi có attention và value là một hiệu và phép nhân trên mỗi ô mỗi head.

## Kiểm tra và bác bỏ

- Ứng viên duy nhất dùng phép đẩy ở hai miền. Đối chứng giữ nguyên, ngắt tương tác bằng cách thay value CLS bằng value của patch nhận, bỏ hẳn cạnh rồi chuẩn hóa, thay value CLS bằng 0, và đổi dấu value CLS quanh gốc. Hai đối chứng chỉ thay một miền giữ đối tác ở mô hình gốc. Đã có các phép xóa cạnh hay value ở nhánh cũ. Các đối chứng ở đây phải cùng vị trí và cùng đầu đọc.
- Kiểm tra đồng nhất thức dạng tổng và dạng hiệu, trường hợp tịnh tiến chung trong value, trường hợp mọi nguồn giống nhau, lô so với một ảnh, khớp mô hình gốc ở mọi truy vấn. Báo cả chuẩn của thay đổi so với thông điệp gốc và cosine trước và sau can thiệp.
- Giữ chỉ khi mAP đạt 71,39, cận dưới 95% dương so với fixed-prefix zero-data, 69,389 lịch sử và cả bốn phép ngắt, bỏ cạnh, đặt 0 và đổi dấu quanh gốc. Bootstrap ghép theo 25 lớp, 5.000 lượt seed 42. Báo P@100, tỷ lệ tìm đúng nguồn trong top 10, B1 làm mốc sau chấm. Phân tích hiệu chính của từng miền, hiệu giữa hai miền và tương tác bằng bốn khoảng đồng thời Bonferroni 95% với 50.000 bootstrap lớp. Nếu trượt, không thử hệ số đẩy khác, không đổi tầng hay chọn lại một cấu hình đối chứng.
