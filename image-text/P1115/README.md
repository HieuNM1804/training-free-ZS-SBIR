# P1115 | Đổi cách đọc CLS có sửa được xung đột không?

Trong 89 / 82 xung đột P1114, CLIP gốc chọn đúng 4 / 5, FP thuần 8 / 20, F49 chỉ 0 / 2. Có 78 / 61 ca sai với cả bốn cách đọc. Chưa xác định được tầng gây lỗi.

Không đạt điều kiện ở plan.md. N49 là mốc, FP lấy riêng thông điệp attention từ 49 patch với query cố định. F49 cũng dùng query cố định nhưng giữ residual và MLP. Tính trên các tên ánh xạ được, dùng nhãn chỉ để hậu kiểm. Hàng union dùng nhãn chọn đúng nếu bất kỳ cách đọc nào đúng, chỉ là cận tham khảo. Bootstrap hiệu số theo lớp 10.000 lượt seed 42. Chạy audit.py với P1111, P1028 và P1108. Các số đo tên không phải điểm truy hồi.
