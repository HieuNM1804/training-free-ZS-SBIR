# Hướng thay đổi khi đọc cùng ảnh bằng FP có khớp qua một từ chung?

[Thử nghiệm ảnh nguồn](SOURCE_TEST_RESULTS.md) cho thấy FP giữ thông tin về cá thể, đồng thời cứu được ảnh khác cùng lớp ở một số truy vấn P376 bỏ sót. [Cộng FP trực tiếp](SECOND_ORDER_RESULTS.md) và [bỏ trục từ theo ảnh tham chiếu](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/6bc24617/docs/results/noun-conditioned-tangent/README.md) đều thiếu lợi thế đáng tin cậy. Thử đo quan hệ giữa hai thay đổi của cách đọc thay vì chiếu bỏ một từ.

Gọi x, y là Q và B chuẩn đơn vị, f, h là hai đầu đọc FP. Lấy hướng đơn vị u của f trừ (x·f)x và v của h trừ (y·h)y. Đây là hướng chuyển từ đầu đọc giữ residual và MLP sang FP trên cùng một ảnh. Ở sketch còn đổi query, nên không thể quy riêng cho MLP. Với t là từ chuẩn đơn vị, dịch chuyển song song theo cung ngắn trên mặt cầu từ x tới t cho u − a(x+t) với a = (u·t)/(1+x·t). Tương tự phía photo với b. Bảo toàn độ lớn, chuyển cả hai về cùng không gian vuông góc với t.

**Giả thuyết**. Nếu cùng từ giải thích đúng hai ảnh, hai chuyển động từ cách đọc phục vụ nhận biết qua từ tới cách đọc FP sẽ còn tương đồng sau khi chuyển về từ đó. Ước lượng bằng kỳ vọng cosine theo xác suất đóng góp của từng từ w tỷ lệ với q(w)p(w) trong P376. Với mọi từ, tích vô hướng mới bằng

$$u^\top v - a x^\top v - b u^\top y + ab(x^\top y-1).$$

Có thể tính kỳ vọng D bằng bốn tích ma trận qua toàn từ điển. Kiểm tra số với chuyển trực tiếp từng từ. Đặt K là log tích phân bố P376, λ = 2,824913… theo [đối chứng đã khóa](SECOND_ORDER_PROTOCOL.md). Kiểm định một điểm K + λD. Đây là lựa chọn đơn vị cho so sánh với phép cộng FP. Không có kết quả ước lượng λ từ dữ liệu.

Đối chứng FP, P376, K + λ cosine FP, K + λ cosine hai hiệu vector đơn vị, chỉ dùng u·v, dịch thẳng từ x tới y, tráo từ neo giữ nguyên xác suất, D đứng riêng. Kiểm tra mAP, trắng 200, P@K, hạng đầu, R@1 giữa 100 nguồn cùng lớp chỉ sau xếp hạng. Kiểm tra ở nhóm FP mạnh và P376 trắng như thí nghiệm trước. Bootstrap ghép lớp 10.000 lần, seed 42. Chỉ xem xét phát triển khi vượt P376, cộng FP, chuyển thẳng và neo tráo trên hai split với CI 95% dương và có tác dụng ở R@1 nguồn. Không mở TU. Dịch chuyển song song trên mặt cầu là công thức chuẩn. Phần cần kiểm tra là dùng từ khớp của cặp làm điểm chung cho hai thay đổi đầu đọc, chưa khẳng định tính mới.
