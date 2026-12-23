# Bỏ phần attention ghi trực tiếp trên photo, giữ đầu vào MLP

Khóa trước khi viết phép can thiệp. Ứng viên thứ 17, khác với bỏ cả attention ở [thử nghiệm 16](bypass-results.md). Chỉ dùng Ext‑1 để phát triển, không học, không gradient, không TTA, không text, ảnh seen hay tham chiếu từ gallery. Giữ nguyên OpenAI CLIP ViT-B/32, 14.179 sketch, 17.100 photo, mọi chỉ số trùng, một lượt ViT và vector 512 chiều. Cosine và evaluator chuẩn giữ nguyên.

## Động cơ và rủi ro

[Khác biệt ở bước attention 11](individual.md) đến chủ yếu từ phía photo. Nếu bỏ nguyên lượt attention ở photo, mAP lớn hơn khi chỉ bỏ ở sketch 2,279 điểm. Mặt khác, chênh lệch giữa tác dụng của MLP có và không có attention là 4,978 mAP khi thay hai miền. Có thể phần attention được ghi trực tiếp vào patch gây hại trên photo trong khi phần làm đổi trạng thái MLP giúp nhận dạng. Hai quan sát trên chưa chứng minh điều này, đặc biệt vì tác động từ cả hai miền chưa chắc áp dụng cho một phía.

[Gandelsman và cộng sự, ICLR 2025](https://arxiv.org/abs/2406.04341) tách đường qua residual khỏi đường qua khối xử lý tiếp theo khi phân tích neuron CLIP. Đảo thứ tự hai thành phần được xét, ở đây tách đường attention → MLP trong cùng block. [PaLM](https://arxiv.org/abs/2204.02311) có tiền lệ về cấu trúc song song. Không tái lập quá trình huấn luyện hay dùng text. Phần thử riêng trong SBIR là cho attention điều khiển đầu vào của MLP mà không đưa trực tiếp thông điệp attention vào biểu diễn photo.

## Một cơ chế

Gọi X là đầu vào block 11, $A=\mathrm{Attn}_{11}(\mathrm{LN}_1(X))$ và $M(T)=\mathrm{MLP}_{11}(\mathrm{LN}_2(T))$. Ở các nhánh đối chứng cũng luôn có đúng một MLP.

$$
U_{ij}=X+iA+M(X+jA),\qquad i,j\in\{0,1\}\\
f_{ij}=F_{\rm fixed}(U_{ij}[1:])\\
s(q,g)=f_{11}(q)^\top f_{01}(g).
$$

Bit thứ nhất cho biết A có được cộng trực tiếp vào residual hay không. Bit thứ hai cho biết MLP có nhận A hay không. 11 là mô hình gốc, 00 bỏ cả hai đường attention và khớp 01 của thí nghiệm 16, 10 chạy attention và MLP song song, 01 chỉ giữ đường qua MLP. Số 01 ở đây có nghĩa khác bảng hai nhánh của lần trước. Khi triển khai 01, tính X+A như cũ để đưa vào MLP, đổi duy nhất nơi cộng residual sau MLP thành X. Không tính hiệu hai vector đã chuẩn hóa hoặc hai điểm số. Kiểm tra $U_{11}-U_{01}=U_{10}-U_{00}=A$ và hệ thức đường MLP trước đầu đọc. Tương tác khác 0 trên AP không phải là tương tác cộng trong U.

## Kiểm chứng

- **Ứng viên duy nhất** là 11 phía sketch và 01 phía photo. Với từng miền giữ đối tác ở 11, chấm cả bốn trường hợp. So riêng hai phía với cùng cách tách đường. Cả hai lượt 11 phải trùng đủ điểm gốc theo từng truy vấn. 00 phải trùng đúng bản bỏ attention mỗi phía của [bảng trước](bypass.csv). Kiểm tra thời điểm xuất hiện tương tác bằng chuẩn thay đổi trước và sau đầu đọc, không so mAP của điểm cộng giả lập.
- Tính đóng góp đường trực tiếp bằng trung bình hai chênh lệch 10 trừ 00 và 11 trừ 01. Tính đóng góp qua MLP tương tự với bit thứ hai. Tổng phải đúng bằng 11 trừ 00 theo từng truy vấn. So chênh lệch đóng góp mỗi đường giữa hai miền. Bốn đóng góp và hai chênh lệch dùng khoảng Bonferroni đồng thời 95% theo lớp, 50.000 bootstrap seed 42. Chỉ quy khác biệt theo miền cho một đường nếu khoảng tương ứng loại 0.
- Mốc loại phương pháp giữ nguyên 71,39 mAP và cận dưới 95% dương so với 11, mốc lịch sử 69,389 và 00 cùng phía photo. Dùng 5.000 bootstrap ghép theo 25 lớp, seed 42. Báo trước và sau MLP, P@100, tỷ lệ tìm lại nguồn, mốc B1 sau chấm. Không chọn lại một đối chứng sau khi thấy điểm. Dừng nếu trượt, không dò hệ số residual hay tầng khác.
