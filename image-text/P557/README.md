# P557 · Hai cách đọc trên từng phía có đủ không?

Dùng AP từng sketch của [P241](../P241/README.md). Native là CLS qua text. Route là truy vấn fixed-prefix đọc 49 patch. Giữ β=90, prompt drawing trên sketch, photo of the trên photo, cùng từ điển, cùng phép dot. So P376 chỉ để đặt mốc DD, do DD dùng prompt khác. Ghép đúng checksum truy vấn, gallery, checkpoint, thứ tự photo và nhãn. CI bootstrap ghép theo lớp 10.000 lượt, seed 42.

| Thay đầu đọc | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| Không thay |74,313|72,871|
| Sketch |75,706|72,333|
| Photo |75,072|74,345|
| Cả hai |76,469|73,458|
| Chọn theo AP trong 4 cách |79,952|79,291|

Tương tác giữa hai thay đổi là +0,004 [−0,693, +0,641] / −0,350 [−1,368, +0,931]. Không có bằng chứng hai thay đổi hỗ trợ nhau. Trần của phép chọn một cấu hình cho mỗi truy vấn thấp hơn 80 ở cả hai tập. Trần không áp dụng cho hàm so cặp mới. Thêm DD vào tập lựa chọn sẽ đổi trần thành 80,278 / 80,519. Các trần dùng nhãn, không được dùng khi truy hồi. Không gán kết quả cho ảnh bên nào nói chung. Tái lập bằng report.py, xem audit.csv.
