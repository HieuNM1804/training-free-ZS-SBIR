# Có cần đúng từng token sketch để đạt trần chọn một patch?

## Kế hoạch sau các thí nghiệm với gallery

Hình học của tập vector là một giải thích cạnh tranh với giả thuyết có một patch mang ngữ nghĩa riêng. [Phép xoay cũ](README.md) giữ ma trận Gram giữa patch, nhưng thay đổi các hướng biến thiên so với gallery. Bộ chọn 12/200/400 có thể tận dụng các hướng đó dù từng token không có vai trò đặc biệt. Đối chứng mới giữ phân bố điểm tới bậc hai **trên chính gallery**, kể cả cấu trúc hiệp phương sai giữa mọi cặp photo. Đây là thử nghiệm chẩn đoán, không phải phương pháp suy luận mới.

Cho P gồm 49 hàng patch đơn vị trong không gian FP, f là FP sketch đơn vị và G gồm các photo FP đơn vị. Đặt a = Pf và S = PGᵀ. Với từng sketch, tạo biến đổi trực giao O trên 49 hàng, giữ cố định hai vector 1 và a. Dùng quay Haar trong không gian trực giao với chúng, ba seed 42, 43, 44. Đối chứng là OP. Các tọa độ với f, tổng hàng và ma trận PᵀP bất biến. Suy ra S và OS có cùng trung bình theo hàng và SᵀS = (OS)ᵀOS. Đối chứng không giữ chuẩn mỗi hàng. Dùng điểm thô cho xếp hạng từng hàng vì chia cho chuẩn dương không đổi thứ hạng. Dùng đúng 12 chỉ số của P gốc cho bộ chọn 12/200/400 và chuẩn hóa điểm chọn theo độ lệch chuẩn của từng hàng như cũ. Cố định 12 chỉ số tránh nhầm chuẩn hàng với cơ chế lọc. Biến đổi không tương ứng với một ảnh tự nhiên. Không giả định token CLIP có tính hoán đổi thống kê.

**Hai dự đoán** được đo trước khi phát triển một bộ chọn khác. H1, nếu các hàng thật có giá trị đặc biệt, trần chọn theo nhãn trong 49 hàng và quyền giữ FP phải cao hơn trần của các hàng tổ hợp. H2, nếu bộ chọn hiện tại truy cập được phần đó, nó phải hơn đối chứng sau khi chọn lại. Tính chênh lệch thật trừ trung bình ba seed và khoảng bootstrap 95% theo lớp trên từng split, 10.000 lần với seed 42. Đo riêng nhóm khó đã cố định bằng FP và ghi cả trần từng seed. Dùng toàn bộ 14.179 và 12.694 sketch. Không dùng trần làm kết quả phương pháp.

Cần cận dưới của chênh lệch H1 vượt 1 điểm trên cả hai split để ưu tiên tìm token nguyên vẹn cho một lợi ích lớn hơn moment bậc hai. Ngưỡng này là tiêu chí chọn hướng. Nếu cận trên dưới 1 trên cả hai, chuyển sang nghiên cứu thông tin tập hợp. Trường hợp khác chưa phân định. Đọc H2 độc lập, không loại trừ trường hợp các hàng thật dễ chọn hơn dù trần thấp hơn. Tránh suy diễn rằng một hàng tốt tương ứng với một bộ phận vật thể.

Hai split đã được dùng nhiều lần. Đây là một đối chứng mới trên dữ liệu phát triển. Mọi quyết định về khả năng công bố còn phải đối chiếu với cách đọc QG và các phương pháp có cùng tài nguyên.
