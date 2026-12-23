# Đổi biểu diễn ảnh có thể tái tạo toàn bộ ảnh hưởng của đổi vai trò văn bản?

22/12/2026 · `research/role-span-limit` trên `4922e206` · Chẩn đoán trước chấm · Ext‑1 phát triển · CLIP ViT‑B/32 · T4. [Phép thử đổi chéo](role_semanticcross.txt) cho thấy mẫu câu đúng vai trò thường giảm biến thiên theo lớp đối thủ. Giữ photo ở mẫu câu chuẩn, thay riêng vai trò câu trên cùng truy vấn có thể làm thay đổi A khoảng 4,93 điểm. Cả hai cách đọc đều dùng 512 tọa độ CLIP. Cần tách phần có thể viết bằng biến đổi trong 512 chiều khỏi phần buộc phải thay hệ tọa độ tên. Đây là chẩn đoán sau trích xuất, không đề xuất ghép phần dư vào đầu đọc.

## Giả thuyết và đẳng thức

Giữ nguyên 33.121 tên, μ của z, template, scale và ViT. Với X là ma trận vector văn bản đúng vai trò, Y là ma trận ở vai trò kia, trừ khỏi mỗi ma trận trung bình hàng theo μ. Trừ hằng không làm thay đổi softmax. Trong không gian logit với tích vô hướng có trọng số μ, phép chiếu lên cột Y cho H=(Yᵀ diag(μ) Y)⁻¹Yᵀ diag(μ) X. Đặt G=Y(H−I) và N=X−YH. Tính trực tiếp theo đại số tuyến tính từ hai bảng text, không học tham số, không dùng ảnh hoặc nhãn để tạo H. Khi ma trận đủ hạng, với mọi vector ảnh x và mọi y,

$$\|Xx-Yy\|_\mu^2=\|Nx\|_\mu^2+\|Y(Hx-y)\|_\mu^2.$$

Kể cả chọn y phi tuyến theo x cũng không tái tạo được phần Nx trong logit đã trừ tâm. Điều này không đặt trần AP vì thứ hạng có thể giữ nguyên dù logit thay đổi. Phép chiếu là đại số chuẩn. So với [biểu diễn tương đối của Moschella và cộng sự](https://www.luca.moschella.dev/publication/moschella-relative-representations-2023/moschella-relative-representations-2023.pdf), kiểm tra ở đây là thành phần logit không thể biểu diễn lại bằng một vai trò. [IsoCLIP](https://arxiv.org/abs/2603.19862) phân tích projector của hai encoder. Ở đây hai hệ đo đều là đầu ra của một encoder text.

## Can thiệp và quyết định

Trên đủ 14.179 sketch và 17.100 photo giữ trùng, thay từng miền một. Đối chiếu bốn trạng thái Y, Y+G, Y+N, X và giữ phía kia ở X tương ứng của nó. Mỗi trạng thái độc lập qua phép đọc z. Kiểm tra lại từng hàng AP, hai độ sâu và sai số đẳng thức. Báo cả phần năng lượng trừ tâm và phần chênh do đổi vai trò. Dùng bootstrap ghép 25 lớp 5.000 lần seed 42. Kiểm tra chính ở sketch. Nếu bỏ N làm giảm rõ ràng AP so với X ở cả @all và @200, có bằng chứng phần ngoài không gian giúp nhiệm vụ. Nếu Y+G khôi phục phần lớn lợi ích và CI của X trừ Y+G còn qua 0 thì không coi N là cần thiết. Hiệu so với Y+N phân biệt vai trò của hai phần, dùng cả thứ tự đưa từng phần trở lại. Chỉ gọi kết quả phổ quát khi cùng chiều rõ ở hai miền. Không chọn biến thể bằng mAP. Không xem khác biệt hai câu là hiệu riêng của danh từ chỉ miền vì mạo từ cũng khác.
