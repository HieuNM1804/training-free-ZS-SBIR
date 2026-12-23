# Kiểm tra bộ giải mã truy vấn của B1 trên 601 tên

22/12/2026 · Người dùng cho phép cải tiến trực tiếp B1 · `research/b1-inverse-role` nền `4922e206` · Hai T4 · Chỉ Sketchy Ext‑1 phát triển. B1 theo [contrasts.md](../fixed-prefix-routing/contrasts.md), k=601 và β=30. Không dùng cấu hình cũ k=8. Cùng ảnh RGB, cùng hai câu, 601 tên Open Images, cùng checkpoint ViT‑B/32. Mỗi truy vấn dùng chính nó. Gallery giữ nguyên toàn bộ CLS photo chuẩn hóa và 17.100 bản ghi, kể cả trùng. Không dùng 32.520 token thêm trong trích xuất, không hiệu chỉnh lại điểm. Chỉ đọc embedding 601 tên và CLS trong cache đã kiểm tra.

## Vấn đề

B1 gom vector các tên phía photo bằng trọng số nhận được từ sketch rồi biến đổi theo phổ và chuẩn hóa. Với T là ma trận text photo đã bỏ hai trục như B1, W là toán tử đối xứng co giãn theo phổ và p là posterior B1, y₀=normalize(W Tᵀp). Đọc lại y₀ bằng bộ phân loại photo gốc F cho logit tỷ lệ FWTᵀp. Không có bảo đảm thứ tự hay khoảng cách giữa tên khớp p. [Phép chiếu đổi vai trò](role_span.md) cho thấy chuyển đáp ứng logit giữa hai câu bằng nghiệm ở biên quả cầu có thể tái tạo phần lớn lợi ích của một câu trên sketch. Kết quả đó thuộc z, không mặc định đúng cho B1. Cần phân biệt hai đích. Tái hiện được phản ứng của text có đủ để xếp đúng photo thật hay không?

## Thử nghiệm

Gọi ℓ là 601 logit đầu vào softmax của B1, giữ đúng toàn bộ phép chiếu và β=30. Gọi C là phép trừ trung bình qua 601 tên. Dùng lớp photo gốc F, thang logit 100 như W₀. Tìm y của từng sketch sao cho chênh lệch log xác suất giữa mọi cặp tên được tái hiện tốt nhất.

$$
a=C\ell/100,\quad M=CF,\qquad
y_*=\arg\min_{\|y\|\le1}\|My-a\|^2,\qquad
(M^TM+\lambda I)y_*=M^Ta .
$$

Giải bằng phân rã giá trị kỳ dị của bảng text cố định và một nghiệm vô hướng theo ràng buộc chuẩn. Không gradient và không tối ưu token. Nếu nghiệm nằm trong quả cầu dùng chuẩn hóa sau khi đo sai số để xếp hạng cosine đúng B1, báo số lượng riêng. Giữ đối chứng nghiệm tự do rồi chuẩn hóa. So thêm phép đọc bằng T thay F trong chẩn đoán cùng vai trò, vì F thực và T của B1 khác nhau. T chỉ dùng đo lại y, không chấm thêm một phương pháp. Xác nhận nghiệm qua phương trình đối ngẫu. [CBM-zero](https://proceedings.mlr.press/v280/wang25b.html) dùng phép đổi biểu diễn qua concept. [Cross the Gap](https://arxiv.org/abs/2502.04263) làm inversion có tối ưu đầu vào, không áp dụng ở đây. Phép giải ràng buộc chuẩn kế thừa kết quả bình phương tối thiểu chuẩn, không nhận là thuật toán toán học mới.

Dùng riêng một đối chứng không thay trọng số p, thay duy nhất phép đọc photo bằng tổng có trọng số của vector text F gốc rồi chuẩn hóa. Bốn điểm gồm B1 gốc, nghiệm chuẩn, tự do chuẩn hóa, tổng trực tiếp. Kiểm tra nghiệm có giảm lỗi logit và mất tên đầu không. Đo thêm tỷ lệ giữ được thứ tự cặp có trọng số pᵢpⱼ bằng tổng theo hạng chính xác. Hai phía cùng thang 100 ở phép đọc lại. Điều kiện chuyển hướng là phải cải thiện các chỉ số tái hiện, cả mAP@all lẫn @200 và hơn B1 ít nhất 4 điểm với CI95 dương. Nếu lỗi tái hiện giảm nhưng xếp hạng giảm, loại giả thuyết rằng chỉ cần đảo ánh xạ văn bản để cải thiện B1. Không tinh chỉnh β, giá trị riêng hay thêm thành phần bù. So W₀, B1 × W₀ và z ở chế độ phù hợp. Không coi việc vượt mốc B1 đơn lẻ là thành công toàn bộ. Bootstrap 25 cụm lớp, 5.000 lượt seed 42.
