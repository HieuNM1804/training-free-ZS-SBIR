# P1016 · Phân bổ attention theo nhóm patch lặp

Giữ mỗi ảnh gốc. Trên sketch, tìm nhóm lớn nhất có cùng vector trước khi cộng mã vị trí. Tách attention block cuối thành tổng trọng số của nhóm và hai phân bố có điều kiện trong và ngoài nhóm. Đổi độc lập từng phần giữa query tự nhiên N49 và tiền tố cố định F49, giữ nguyên value. Tám cách đọc, F49 photo và một từ điển. P429 giảm khối lượng của nhóm, P430 đổi thông điệp sớm. Ở đây kiểm tra riêng từng thành phần của phép chuyển query. Không đồng nhất nhóm lặp với nền.

| Mẫu | P376 | DD | Trung bình tám | Tối đa có nhãn | Tăng và CI 95% | T4 giây |
|---|---:|---:|---:|---:|---:|---:|
|Ext-1 @all|76.2383|76.4229|76.3594|78.1039|1.8655 [1.550, 2.228]|175.17|
|Ext-2 @200|74.8097|74.5080|74.5826|77.5590|2.7493 [1.800, 3.914]|134.59|

Mỗi hiệu ứng lấy trung bình bốn chênh lệch khi chỉ thay một yếu tố. Đổi cách đọc trong nhóm lặp cho +0,065 [−0,041, 0,182] và −0,150 [−0,314, −0,002]. Cả hai điều kiện [đã đăng ký](plan.md) đều trượt. Loại. Cột tối đa dành cho hậu kiểm trên mẫu 1.000 và 840 truy vấn, đủ gallery. Không giới hạn những cách đổi attention khác.

Kiểm P376 và DD lệch dưới 2,4e−7 AP. Bootstrap ghép cụm lớp 10.000 lần seed 42. Khởi động bằng tensor hằng làm kiểm tra nhóm rỗng thất bại trước chấm. Dùng p1016b.py đã bỏ bước khởi động đó, sau đó report1016.py. [Bảng](effects1016.csv).
