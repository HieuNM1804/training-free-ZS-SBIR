# Biến thiên thông tin khi đã cố định hai tên chính

18/12/2026 · Ext‑1 phát triển · research/equal-semantic-information trên e04f01ef · Tesla T4. [Đổi độ tin cậy của tên chính](refine_swap.md) chuyển cả hai dạng sai lệch, kể cả khi ID đứng đầu không đổi. [Sự đảo chiều ở mức nhóm từ](refine_recurrence.md) và [tổn thất của ảnh trải rộng ở cả hai vai trò](refine_ambiguity.md) là lý do cần phân biệt hai thành phần. Một là độ dài toàn vector, hai là sự phân bổ giữa những từ cạnh tranh trong cùng vector.

Đo B(x) = tổng p(w|x)²/μ(w), là hệ số trùng bằng chứng của ảnh với chính nó, cũng là exp của phân kỳ Rényi bậc hai. Đây là chuẩn bình phương của vector từ bỏ hệ số chung. Kiểm tra trên chính các cặp đã ghép ở thử nghiệm đổi. Cặp có mức ưu tiên H lệch dưới 0,01 và cùng ID đầu của cả hai không gian. Đo xem B nhỏ hơn có nhận diện được phía xác suất đầu thấp hơn 50% hay không qua CI ghép lớp photo, và báo độ trải các phân vị khác nhau của B. Nếu không thì dừng hướng này.

Đối chứng tối giản đưa vector cũ về chuẩn L2, mọi tỷ lệ tọa độ giữ nguyên. So với 78,014 và đo tỷ lệ tìm nguồn trong 100 ảnh nguồn. Không dùng thủ tục này làm điểm bổ sung. Nếu chuẩn hóa L2 đủ vượt mốc cũ qua CI, phải so mọi giả thuyết sau với nó. Phân biệt sự cần thiết của thay đổi phân bổ từ với độ dài. Cân truy vấn, giữ nguyên gallery. Bootstrap 25 lớp 5.000 lần seed 42.
