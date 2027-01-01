# Khi nào thứ hạng của từ là dấu hiệu của một lỗi có thể sửa?

## Kế hoạch trước khi đo liên hệ trong nhóm

Đã xem hai split và các kết quả `ce_dominant`, `ce_contest`. Đây là nghiên cứu thăm dò tiếp theo trên dữ liệu đã dùng. Chưa chọn phương pháp mới. Giữ cố định Q, G và 200 ảnh lân cận. Đặt w là từ đóng góp nhiều nhất vào điểm trung bình của 200 ảnh đầu. X là log cơ số 2 của hạng w theo sketch.

Nếu gallery áp đảo một tín hiệu yếu của sketch, khi X lớn hơn thì (H1) P@200 phải thấp hơn và (H2) bỏ đúng w phải có lợi hơn về AP. Một giải thích khác là nhóm sai có nhiều lớp khó hoặc từ đa nghĩa. Đo độ dốc trên toàn bộ sketch, sau khi trừ trung bình theo lớp, rồi theo cặp (lớp, w). Báo độ phủ có biến thiên X, số lớp, khoảng 95% lấy mẫu lại lớp 10.000 lần với seed 42. Giữ nguyên từng nhóm trong mỗi lần lấy mẫu. Báo thêm tỉ lệ cặp có cùng lớp và từ giữa nhóm P@200 dưới 10 và từ 90 trở lên. Nếu ít nhóm chồng lấn, không suy diễn từ độ dốc cho hai cực.

## Kiểm tra dùng lại gallery

Chia ngẫu nhiên gallery thành hai nửa bằng seed 42 trước khi truy cập nhãn. Lập chỉ mục riêng, mỗi ảnh có 100 lân cận trong cùng nửa. Lấy w và X từ 100 kết quả đầu nửa A, đo P@100 và thay đổi AP khi bỏ w trên nửa B. Đổi vai hai nửa. Với Ext-1 dùng AP toàn nửa. Với Ext-2 dùng AP@100 để giữ gần tỉ lệ cắt. Đây là kiểm tra chẩn đoán, không so trực tiếp với bảng chính. Không coi hai chiều là hai tập dữ liệu độc lập.

Giữ giả thuyết làm cơ sở cho nghiên cứu tiếp nếu các độ dốc trong cùng lớp và từ đều đúng dấu, khoảng theo lớp không chứa 0 ở hai split, kể cả khi tách gallery. Nếu không, dừng dùng hạng làm căn cứ sửa điểm. H2 kiểm tra can thiệp loại từ ở đầu ra, không xác định nguyên nhân bên trong CLIP. Ngay cả khi cả hai qua kiểm tra cũng cần một quy tắc khả dụng không dùng nhãn và đối chứng trên tập chưa xem.
