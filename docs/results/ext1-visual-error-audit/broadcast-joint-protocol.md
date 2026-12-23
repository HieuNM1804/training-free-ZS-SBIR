# Sự bất đối xứng của phần phụ thuộc ảnh có tồn tại khi thay cả hai miền?

Đặt sau khi biết [đóng góp B và Z từng miền](broadcast-bias-effects.csv), trước khi chấm đồng thời hai miền. Chênh lệch 4,599 điểm mAP giữa tác động bên sketch và bên photo đến từ trung bình nhiều cấu hình, kể cả khi B bị tắt. Không thể dùng số này để dự báo gain. Đặc biệt, B và Z gần ngược hướng và U gồm cả hai. Chẩn đoán dưới đây giữ B luôn bật. Chỉ dùng Ext‑1, không thay đổi vector đã tính hay đọc ảnh khác trong quá trình tạo đặc trưng.

## Hai đối chiếu 2 × 2

Đặt $v_{ij}$ là AP của sketch khi phần Z bật theo i ở sketch, j ở photo. MLP nhìn thấy đầu vào gốc như các phép tách trước.

1. Trong ngữ cảnh gốc, G và R giữ nguyên, mỗi phía nhận B11 hoặc 111. Ba trạng thái đã biết từ trước. Chỉ chấm thêm cặp B11 với B11.
2. Trong ngữ cảnh không có hai phần G và R, mỗi phía nhận B00 hoặc 100. Chấm đủ bốn tổ hợp. Không dò các cách trộn hay trọng số khác.

Hai trạng thái B và B+Z ở đây là hai mức của một nhân tố. Số 0 hoặc 1 trong $v_{ij}$ chỉ trạng thái của Z theo miền, khác với ký hiệu U, G, R.

$$
D_q=\tfrac12(v_{10}-v_{00}+v_{11}-v_{01}),\quad
D_g=\tfrac12(v_{01}-v_{00}+v_{11}-v_{10})\\
D_q-D_g=v_{10}-v_{01},\qquad I=v_{11}-v_{10}-v_{01}+v_{00}.
$$

Kiểm tra đồng thời bốn lượng trên mỗi ngữ cảnh bằng Bonferroni cho tám khoảng mAP 95%, lấy lại mẫu ghép theo 25 lớp, 50.000 lượt seed 42. Chỉ coi hướng bất đối xứng lặp lại nếu cả hai khoảng cho $D_q-D_g$ dương. Dấu tương tác chỉ là hiệu trên mAP. Báo thêm chênh lệch từng cấu hình so với mô hình gốc cùng khoảng 95% mô tả. Ghi P@100 và tìm đúng nguồn trong top 10. Nếu có cấu hình qua ngưỡng điểm, vẫn xem đó là đối chứng phân tích được thiết kế sau khi đã xem điểm từng phía. Không nâng thành phương pháp mới hoặc tính là thử nghiệm độc lập.
