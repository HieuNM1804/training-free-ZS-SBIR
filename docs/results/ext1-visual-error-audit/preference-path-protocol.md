# Lệch riêng theo lớp trên ảnh sai xuất hiện ở bước nào?

Chẩn đoán sau [đảo vai hai miền](reversal-protocol.md). Mục tiêu là phân bổ chính xác phần lệch riêng theo lớp đã đo cho các bước của đầu đọc 49 patch, không chọn tầng bằng điểm. Giữ nguyên 62.261 cặp photo sai và cách tách nguồn. Cố định vector gallery ở fixed-prefix cuối block 11 để mọi phép đo xét cùng hệ trục và cùng cặp. Hai GPU tính độc lập đóng góp từ phía sketch và phía photo nguồn.

Với t là trạng thái trong [quỹ đạo patch](trajectory.md) từ lúc mới có embedding đến sau MLP 11, đặt $D_{t,f,c,e}$ là chênh lệch điểm của hai photo sai trong cặp e, trung bình theo 50 nguồn của lớp c trong nửa f. Lấy hiệu giữa phía sketch và photo nguồn rồi trừ trung bình qua 24 lớp c còn lại để được $H_{t,f,c,e}$. Dùng đầu ra cố định t = 22 làm hướng tham chiếu trong nửa khác. Đặt

$$
A_t = \frac12\operatorname{mean}_{c,e}
 (H_{t,A,c,e}H_{22,B,c,e}+H_{t,B,c,e}H_{22,A,c,e}).
$$

Đo trong từng lớp photo trước, cuối cùng lấy trung bình 25 lớp. Bước đầu vào mang $A_0$, bước t đóng góp $A_t-A_{t-1}$. Tổng đúng bằng $A_{22}$ đã đo khi đảo vai. Tách thêm đóng góp sketch và photo của mỗi số hạng theo tuyến tính. Đo song song biên cosine cùng lớp trừ khác lớp của mỗi vector sketch trên **toàn bộ 17.100 photo** với trọng số đều từng truy vấn. Đây là đo mức phân biệt trên gallery cố định. Không diễn giải thay đổi giữa hai đầu đọc là can thiệp nhân quả vào một block hoặc mức thay đổi mAP.

Chỉ kiểm tra ba bước cuối nổi bật ở [quỹ đạo trước đó](trajectory.md), gồm MLP 10, attention 11, MLP 11. Dùng khoảng đồng thời Bonferroni 95% cho sáu hiệu, 50.000 bootstrap lớp, seed 42. Với A, lấy mẫu lớp photo. Với biên nhận dạng, lấy mẫu lớp truy vấn. Chỉ xem xét bước làm tăng lệch riêng theo lớp và giảm biên với cả hai khoảng loại 0. Nếu đồng thời mang thông tin nhận dạng thì không đề nghị bỏ nguyên block. Các bước khác có tính mô tả và chỉ để kiểm tra tổng. Điểm t=22 phải tái tạo A và biên nhận dạng cuối bằng công thức độc lập.
