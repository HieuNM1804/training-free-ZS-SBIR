# P02 | pilot nối nét, Sketchy Ext-1
150 sketch, seed 42, 25 lớp, 17.100 photo. Mỗi lượt chỉ một sketch. Không dùng TU.

|Phương pháp|mAP@all|Số ảnh đúng trong top 200|
|---|---:|---:|
|CLIP|29.298|80.680|
|Z|72.520|153.380|
|close|69.896|148.133|
|dilate|66.890|140.720|
|scatter|71.384|152.260|
|border|72.334|153.520|
|mix_close|71.828|152.020|
|mix_dilate|71.913|152.693|
|mix_scatter|72.394|153.553|
|mix_border|73.115|154.960|

close: Không đạt đủ hai chỉ số so với tất cả đối chứng. Không công nhận giả thuyết.

mix_close: Không đạt đủ hai chỉ số so với tất cả đối chứng. Không công nhận giả thuyết.

Phân tích thăm dò: thay đổi AP của close trên 63 sketch giảm số thành phần liên thông: -2.691 điểm; 87 sketch khác: -2.574. Xem gap_by_group.json. Đối chiếu giữa hai lần khởi động chỉ kiểm tra các chỉ số Z, chưa so toàn bộ điểm.