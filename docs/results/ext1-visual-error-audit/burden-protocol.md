# Lỗi lặp theo ảnh gallery hay theo cặp lớp?

Thử trên fixed-prefix zero-data gốc, Sketchy Ext‑1, cùng thứ hạng đã chấm với 14.179 truy vấn và 17.100 ảnh. [Querybank Normalisation](https://arxiv.org/abs/2112.12777) nhận diện ảnh hay xuất hiện ở đầu danh sách. [NeighborRetr](https://arxiv.org/abs/2503.10526) lưu ý rằng một lân cận được chọn nhiều lần có thể chứa thông tin ngữ nghĩa có ích. Không dùng querybank hoặc phép chuẩn hóa danh sách để thay đổi thứ hạng.

## Phân bổ và kiểm tra chéo

Với ảnh đúng thứ j tại hạng $r_j$, mỗi ảnh sai đứng trước nhận chi phí $1/(Pr_j)$. Chi phí của ảnh đúng đó là $(r_j-j)/(Pr_j)$. Mỗi bên cộng độc lập bằng $1-AP$. Không cộng hai lần. Giữ đúng cách phá hòa trên điểm đã đổi thang và đầy đủ bản trùng. Ở từng bên cũng đo riêng số lần bị đảo hạng với trọng số đều trên cặp, thay cho chi phí AP.

Dùng đúng hai nửa nguồn A, B của [phép đo trước](disjoint-protocol.md), không có ảnh nguồn chung giữa hai nửa. Mỗi nguồn có cùng trọng số. Trong từng lớp truy vấn c, xếp hạng **chi phí phân tích** của từng photo trên A và đo tỷ phần chi phí của B rơi vào 10% ảnh được ghi nhận nhiều nhất. Đổi A/B và lấy trung bình. Chỉ phân tích hậu nghiệm, không thay xếp hạng truy hồi. Trong mỗi lớp photo lấy đúng 10% khối lượng ảnh bằng chia đều trọng số ở ngưỡng hòa.

- **Ảnh đúng thường bị bỏ sót.** Xếp theo mất mát của ảnh khi truy vấn cùng lớp. So với tỷ phần 10% kỳ vọng nếu chọn đều.
- **Ảnh sai của đúng cặp lớp.** Xếp riêng trong từng lớp photo theo chi phí với truy vấn lớp c của nửa còn lại. Câu hỏi là ảnh gây nhầm cho các sketch của lớp c có lặp không.
- **Ảnh sai xuất hiện ở nhiều lớp.** Xếp bằng chi phí trung bình qua các lớp truy vấn ngoài c và lớp của photo, tiếp tục dùng nửa nguồn còn lại. Đo xem một ảnh có thu hút nhầm lẫn từ nhiều lớp không. Ba phép đo có cùng ngân sách chọn 10% trong từng lớp ứng viên.
- Báo thêm phần giảm mức tập trung khi chuyển từ cùng lớp truy vấn sang các lớp khác, giữ mọi photo. Đối chứng riêng bằng chỉ xét 14.600 photo không phải ID ảnh mẫu trong bảng chi phí, không xếp lại bất kỳ danh sách nào.

## Kiểm tra khả năng nhận ra ảnh có vấn đề từ chính nó

Không dùng nhãn để trích xuất. Định trước hai đối chứng đo độ chắc chắn của mô tả. Độ dài z trước khi chuẩn hóa trong fixed-prefix là đại lượng thứ nhất. Độ đồng thuận là đại lượng thứ hai. Gọi $t_{hi}=v_{hi}B_h$, $z=\sum_{hi} a_{hi}t_{hi}$. Độ đồng thuận bằng $\|z\|/\sqrt{12 \sum_{hi}a_{hi}\|t_{hi}\|^2}$, nằm trong [0,1] nhờ Jensen. Cả hai tính độc lập từ photo và trọng số mạng. Dự báo ảnh thuộc 10% thấp nhất trong từng lớp sẽ đóng góp nhiều vào mất AP khi đáng lẽ là ảnh đúng hoặc khi gây nhầm lẫn. Chỉ là phép đo khả năng giải thích, không đưa ngưỡng hay phân bố gallery vào phương pháp.

Nguyên tắc quyết định trước khi biết số liệu. Nếu ảnh gây nhầm đúng cặp lớp lặp lại nhiều hơn ảnh hay gây nhầm chung, cần ưu tiên cơ chế bảo toàn phân biệt nội dung. Nếu 10% thấp nhất theo một đại lượng độc lập chiếm hơn 10% chi phí ảnh sai và ảnh đúng với cả hai cận dưới dương sau khi trừ 10%, xem xét mô hình hóa bất định từng ảnh. Nếu chỉ một phía thỏa, không diễn giải đây là đại lượng tin cậy phổ quát. Bootstrap ghép cặp theo 25 lớp truy vấn, 5.000 lượt seed 42, giữ gallery, nhóm tham chiếu và phép chia nguồn cố định. Dùng Bonferroni cho bốn kiểm tra chất lượng chính với 50.000 lượt.
