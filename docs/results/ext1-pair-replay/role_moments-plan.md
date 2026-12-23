# Biểu diễn bằng kỳ vọng đáp ứng của cả hai vai trò văn bản

22/12/2026 · `research/dual-role-moments` nền `4922e206` · Khóa trước MVP · Ext‑1 phát triển, hai T4, CLIP ViT-B/32. [Đổi chéo](role_semanticcross.md) xác nhận vai trò câu bù một phần thay đổi đối thủ. [Phép chiếu logit](role_span.txt) khôi phục 4,21 trong 4,93 điểm tăng trên sketch dù không tái tạo được hết sự thay đổi. [Ép chuẩn](role_unitspan.txt) cho kết quả tương tự. Ở z, phép so qua tên tăng mAP và [làm giảm khả năng nhận đúng nguồn](role_preference.md). Có thể trùng một tên cụ thể ảnh hưởng quá mức so với thông tin mà CLIP thực sự có thể truy vấn qua cả hai vai trò. Đây là giả thuyết mạnh hơn sự kiện có sai số ở logit. Nếu thất bại sẽ không thêm phần dư để cứu.

## Nguyên lý duy nhất

Với mỗi token hoặc tên w đã cố định trong 33.121 tên, đặt f(w) là cặp vector text từ hai vai trò D và F. Đặt m, C là trung bình và hiệp phương sai của f theo tiên nghiệm μ của z. Một ảnh chỉ cho một phân bố p qua mẫu câu đúng miền và logit 100 của CLIP. Thay chỉ mục mỗi tên bằng kỳ vọng đáp ứng của phép đo CLIP bất kỳ trong hai vai trò.

$$
b_x=\mathbb E_{p_x} f-m,\qquad
h_x=\sqrt{\mu_{min}}(1,C^{-1/2}b_x),\qquad
s(x,y)=h_x^T h_y .
$$

Nếu C suy biến, chỉ làm việc trên ảnh tuyến tính của C. Chỉ có một phép lấy kỳ vọng trên cùng p, không có hai posterior hay phép cộng hai nhánh. Hiệp phương sai có các tích chéo giữa hai vai trò. Tọa độ 1 là hằng số cho mọi ảnh nhằm giữ chính xác gốc của tích trong z, không làm đổi thứ hạng thực. Không chỉnh prior, k, nhiệt độ hay hệ số. Không dùng ảnh của phân bố gallery khi mã hóa. Lưu tối đa 1.025 số mỗi ảnh. Tính bằng QR trên cột của √μ nhân [1,f−m] để tránh nghịch đảo số nhỏ. Dùng tích vô hướng trực tiếp, không chuẩn hóa từng ảnh sau QR.

## Mệnh đề kiểm tra

Viết u=√μ, z=√μmin p/u. Các vector thăm dò tuyến tính của CLIP là không gian cột của ma trận có hàng uᵥ(1,f(v)−m). Gọi Q là một cơ sở trực chuẩn. h tương đương Qᵀz đến phép đổi cơ sở trực chuẩn. Tích h giữ nguyên tích của z với mọi thăm dò, kể cả log-odds của bất kỳ hai ảnh trong mỗi vai trò. Trong các bản đồ tuyến tính A thỏa ‖A‖≤1, giữ tích với các thăm dò, h có hạng nhỏ nhất. Cụ thể, nếu M=AᵀA và Mv=v với các v thuộc không gian thăm dò, hạng của M ít nhất bằng số chiều của không gian này, dấu bằng buộc M=QQᵀ. Phát biểu chính xác áp dụng cho mọi vector đầu vào trong không gian tên. Không hứa hẹn giữ thứ hạng khi hai vế cùng là đáp ứng phi tuyến.

Có một phát biểu mạnh hơn với phép ghép hai phía khác nhau. Nếu M giữ Mv=v với v thuộc không gian photo và Mᵀu=u với u thuộc không gian sketch và ‖M‖≤1 thì M cũng giữ cả hai không gian từ cả hai phía. Thật vậy, một vector cố định đạt dấu bằng trong bất đẳng thức Cauchy cho Mᵀ. Hạng nhỏ nhất vẫn cần cả hợp tuyến tính hai không gian. Khi bỏ ràng buộc chuẩn, phép chiếu xiên có thể giảm hạng nhưng có thể khuếch đại nhiều khi hai hướng gần vuông góc. Chỉ chứng minh và đo giá trị kỳ dị, không dùng để chấm phương pháp khác.

## Tiền lệ và phản chứng

Kế thừa [CLIP](https://proceedings.mlr.press/v139/radford21a.html), [positive-pair kernel](https://arxiv.org/pdf/2210.01883#page=3) và hình học [Fisher kernel](https://proceedings.neurips.cc/paper_files/paper/1998/file/db1915052d15f7815c8b88e879465a1e-Paper.pdf). Hạt nhân trên tương đương kernel của kỳ vọng thống kê đủ đã làm trắng, không nhận đó là công thức nền mới. Không tính gradient. Câu hỏi riêng là liệu bảo toàn chính xác mọi phép đo CLIP tuyến tính qua hai vai trò có loại được lỗi do khớp tên quá chi tiết, cùng giới hạn về số chiều để bảo toàn. Phải so với phương pháp đầy đủ.

MVP một lần. Đối chứng thay bảng F trong thống kê f bằng hoán vị hàng trong từng nhóm đồng prior, seed 42, giữ D và posterior gốc mỗi phía. Cùng số chiều, cùng thông tin lexical từng bảng, phá quan hệ đúng của hai vai trò. Có thể còn khác phân bố đòn bẩy từng tên, không diễn giải như kiểm định hoán vị. Dùng cùng cơ sở cho sketch và photo. Đối chiếu z trước đó, B1 và B1 × W₀ đã kiểm tra. Báo năng lượng được giữ sau trừ hằng, khả năng thắng nguồn, mAP@all, P@100 và mAP@200 phụ trên 14.179 sketch, 17.100 photo bao gồm toàn bộ bản trùng. Kiểm tra số đo gốc và độ nhạy làm tròn. Bootstrap ghép 25 cụm lớp, 5.000 seed 42.

Vì phát triển trực tiếp từ z, chỉ giữ làm phương pháp chính nếu tăng đủ lớn, quy ước +1,5 điểm so với z trên Ext‑1 và CI95 dương so z, đối chứng hoán vị, B1 × W₀. Cần cùng dấu ở @200 và không mất khả năng nhận đúng nguồn. Không thay mục tiêu chung của dự án. Nếu nén chỉ giữ điểm tương đương, báo lợi ích tính toán riêng. Nếu giảm, dừng ngay, không nâng số chiều, ghép nhánh hay thêm tham số.
