# P269 và P270 · Khi biết phân biệt hai tên mà vẫn nhận sai ảnh

Mẫu phát triển cố định 40 sketch mỗi lớp. Giữ toàn bộ 17.100 và 12.552 ảnh. AP@all cho Ext-1, AP@200 cho Ext-2. Điểm theo Route hai phía, 32.875 từ, β=90. Đánh giá chỉ sau khi nhận bảng điểm. Không đưa nhãn vào hàm truy hồi. Không thử TU-Berlin.

Với mỗi ảnh đúng ở hạng r, mỗi ảnh sai phía trước chịu 1/(rN) đơn vị phần AP mất, N là số ảnh đúng được tính trong cutoff. Tổng bằng 1−AP khi N>0. Khi N=0, báo riêng 36 truy vấn Ext-2. Gọi y là tên lớp truy vấn và j là tên ảnh sai. Q kiểm tra q_y>q_j, P kiểm tra p⁺_y>p⁻_y, B kiểm tra p⁻_j>p⁺_j. Các điều kiện này không đòi hỏi tên đúng đứng hạng 1. Với QPB, tính D=q_y(p⁺_y−p⁻_y)+q_j(p⁺_j−p⁻_j). D dương và tổng âm thì phần còn lại của từ điển đảo dấu. Không trộn các cặp hòa hoặc thiếu tên.

| Đại lượng trên pilot | Ext-1 | Ext-2 |
|---|---:|---:|
| Route |76,63|72,94|
| Phần mất có đủ tên và không hòa |20,22|16,43|
| Phần mất QPB |12,56|8,24|
| Phần mất QPB có D dương |8,46|6,37|
| Tỷ lệ trong QPB và CI95 theo lớp |67,33% [60,46, 74,38]|77,32% [66,21, 88,19]|
| Trong hàng D dương, phần mất có tên đúng ngoài 32 từ đầu |6,28|5,48|
| Chọn tên đúng nếu có trong top 32, nếu thiếu thì giữ Route, dùng nhãn |79,34|75,06|
| Chọn cột tốt nhất theo nhãn trong top 32 |85,48|89,73|

Phần lớn đảo hạng loại này xảy ra khi chính tên lớp đúng có khối lượng rất nhỏ. Dấu đúng có thể vô dụng. Không suy rằng xóa các từ còn lại sẽ giúp hay rằng sketch đã nhận dạng được lớp. Không thể dùng tên thật ở suy luận. Các chẩn đoán hồi cứu trong repetition.csv có dùng truy vấn khác hoặc nhãn, chỉ phục vụ phân tích. Tỷ lệ CI bootstrap theo cụm lớp 10.000 lượt seed 42. Các lớp và mẫu được tái sử dụng để phát triển.
