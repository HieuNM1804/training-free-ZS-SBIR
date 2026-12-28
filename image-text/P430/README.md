# P430 · Thông tin truyền tới các vị trí có nội dung lặp

Loại. Mẫu 1.000 / 840 sketch, 17.100 / 12.552 photo DD, dot, β=90. Thay thông điệp bên ngoài nhóm lặp bằng trung bình nhóm rồi truyền qua các block sau. Đảo vòng chỉ hoán vị trong nhóm, giữ cả tập các thông điệp nhận. CI ghép theo lớp, 10.000 lần seed 42.

|Can thiệp ở block 1–11|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Đồng nhất bên ngoài|75,819|73,599|
|Δ và CI 95%|−0,604 [−1,136, −0,124]|−0,909 [−1,887, −0,047]|
|Đồng nhất bên trong|75,285|74,237|
|Đồng nhất cả hai|75,318|73,968|
|Đảo vòng bên ngoài|75,883|73,798|

Trên mẫu này, thay đổi vị trí thông tin nhập từ bên ngoài nhóm làm giảm AP ngay cả khi giữ các giá trị trong nhóm. Các patch có cùng đầu ra conv1 không thể coi là những vị trí thay thế được cho nhau trong phép can thiệp này. Không khẳng định mọi khác biệt có ích, không quy kết vai trò riêng cho nền trắng, không nâng kết quả mẫu thành kết quả toàn tập. Kết quả chưa điều chỉnh kiểm định nhiều giả thuyết. Hai sai số tối đa nhỏ hơn 1e-5, xem [kiểm tra](mechanism.csv). Tỷ số năng lượng dùng tổng bình phương độ lệch từng thành phần bên ngoài chia tổng của hai thành phần riêng, không cộng số hạng chéo.

Chạy start430.py relay430a, measure.py, mechanism.py như P429. [Kế hoạch](plan.md), [điểm](scores.csv).
