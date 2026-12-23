# Chiếu bỏ hướng của hằng số có giúp không?

**Loại ứng viên 18.** Khi buộc thông điệp được ghi trực tiếp từ attention 11 vừa thống nhất trên các nguồn vừa vuông góc với hằng số B của CLIP, mAP trên Sketchy Ext‑1 là **69,653**. Chỉ yêu cầu điều kiện thứ nhất đã đạt 70,190. Mốc phải đạt là 71,39.

[Thiết kế và phương trình trước khi chạy](affine-protocol.md) · [Mã ứng viên](../../../experiments/ext1_visual_error_audit/mvp/affine.py) · [Kiểm tra và tái lập](reproduce-affine.md) · [Sổ ứng viên](candidates-18.csv)

## Lý do và phép thử

[Chẩn đoán trước](broadcast-results.md) cho thấy thành phần phụ thuộc trạng thái Z và vector cố định B gần ngược chiều. Cả hai cộng lại thành thông điệp U khi đọc đều. Câu hỏi là phần dọc B chỉ điều chỉnh mức bias hay còn giúp xếp hạng. Ứng viên dùng thông điệp gần nhất theo chuẩn bình phương trong không gian các bảng có mọi hàng giống nhau và vuông góc với B.

$$
u=\bar T-\frac{\langle\bar T,B\rangle}{\|B\|^2}B,\qquad \bar T=U=B+Z.
$$

Giữ đường vào MLP như cũ. Dùng cùng một công thức ở cả hai miền. Chỉ có thông điệp trực tiếp bất biến với thay đổi đại số đã nêu. Trạng thái trước và sau MLP vẫn có thể chứa bias. Phép đo không có văn bản, ảnh seen, thống kê gallery hay tham số cần chọn. Cả 14.179 sketch và 17.100 photo, kể cả các chỉ số trùng, đều được chấm bằng cosine của hai vector 512 chiều.

## So sánh trong cùng điều kiện

| Cách ghi thông điệp | mAP | P@100 | Đúng ảnh nguồn ở top 10 (%) |
|---|---:|---:|---:|
| Fixed-prefix zero-data | 69,159 | 76,854 | 3,759 |
| Đọc đều U | 70,190 | 77,856 | 3,399 |
| **Ứng viên, giữ phần của U vuông góc B** | **69,653** | **77,317** | **3,265** |
| Giữ phần của U dọc B | 69,554 | 77,376 | 4,034 |
| Chỉ bỏ hướng B, giữ cách attention chọn nguồn | 69,295 | 76,584 | 3,738 |
| Ortho-F tại attention 11 | 69,781 | 77,385 | 3,879 |
| Từ U, chỉ chiếu ở sketch | 69,774 | 77,586 | 3,406 |
| Từ U, chỉ chiếu ở photo | 70,457 | 78,176 | 3,590 |

[Bảng đầy đủ](affine.csv) · [Hiệu so với từng mốc](affine-vs.csv) · [Tác động theo miền](affine-effects.csv) · [Hình học trước và sau](affine-features.csv).

[Oh và cộng sự, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/file/67c15da4a9340140c60783d9a175fd3f-Paper-Conference.pdf) chiếu cập nhật vuông góc với đầu vào của residual. Đối chứng Ortho-F áp dụng công thức (3) của bài gốc tại một vị trí trên mạng đóng băng. Ứng viên chuyển phép chiếu sang không gian bảng value. Chênh lệch so với Ortho-F là −0,129 [−1,198, +0,904] điểm. Không có bằng chứng về lợi ích của điều chỉnh này.

So với U, chiếu ở cả hai phía làm mất **0,538 [0,209, 0,871] điểm mAP**. So với fixed-prefix là +0,494 [−0,544, +1,486]. So với mốc 69,389 dùng 4.096 ảnh seen là +0,264 [−2,292, +3,093]. So với B1 bằng 68,803 là +0,850 [−3,381, +5,749]. Hai mốc sau chỉ để đối chiếu khi đã chấm. Khoảng 95% từ 5.000 bootstrap ghép theo 25 lớp.

## Bỏ cùng một hướng gây hại ở đâu?

Hướng dọc B chiếm trung bình 17,60% năng lượng U ở sketch và 7,99% ở photo. Cosine trung bình giữa hai vector truy hồi trước và sau chiếu tương ứng là 0,9870 và 0,9957. Phần dọc B vẫn chứa một hệ số phụ thuộc ảnh. Ngay cả khi chỉ giữ phần dọc B trong thông điệp, các đường còn lại vẫn có đầy đủ thông tin ảnh.

Lấy trung bình hai thứ tự thay đổi hai miền từ U sang ứng viên, hiệu ứng trên mAP ở sketch là **−0,610 [−1,075, −0,133]** và ở photo là +0,072 [−0,029, +0,172]. Chênh lệch sketch trừ photo là −0,683 [−1,193, −0,138]. Tương tác −0,388 [−0,778, +0,111] còn bất định. Bốn khoảng đồng thời hiệu chỉnh Bonferroni với 50.000 bootstrap lớp, seed 42.

**Kết luận.** Việc một trục được xác định hoàn toàn từ tham số CLIP không đủ để xem mọi biến thiên trên trục đó là nhiễu. Loại nó làm hại sketch trong điều kiện đọc đều. Chưa xác định hệ số đó mang thông tin vật thể, thể hiện phong cách nét hay chỉ giúp cân bằng độ lớn trước đầu đọc. Không chọn lại đối chứng một phía, không thử hệ số bù và không chỉnh theo bộ khác.
