# P449 · Trong nhóm lỗi nặng vẫn phân biệt được lớp

Trên 855 / 897 sketch P448 có tên sau 512 ở cả bốn cách đọc. Tìm đủ cặp cho 734 / 817 neo theo [kế hoạch](plan.md). Mỗi bộ so có cùng lớp của photo DD sai đầu tiên thỏa P442. So độ gần cosine với bản vẽ cùng lớp khác nguồn và bản vẽ khác lớp. Báo AUC theo neo, CI ghép cụm lớp neo có điều kiện trên các đối chứng đang có. Cả bốn vector P376 được tái lập với sai số tối đa 0.

|Đại lượng (%)|Ext-1|Ext-2|
|---|---:|---:|
|Patch block 11 trừ CLS block 11|−2,46 [−5,35, −0,32]|−4,16 [−6,27, −1,62]|
|Vector DD|72,88|75,48|
|32.875 cosine trừ trung bình từng truy vấn|72,93|74,94|
|Sau softmax β=90|67,44|69,14|
|DD trừ sau softmax|5,44 [4,36, 6,85]|6,34 [4,90, 8,05]|
|Chọn giữa hai tên đúng của hai sketch khác lớp|79,44|79,25|
|Gán đồng thời hai tên cho hai sketch|88,54|88,74|

Hai hàng cuối dùng tên thật. Chênh khi ghép cặp +9,10 [4,23, 12,48] và +9,49 [3,53, 12,82]. Việc ghép triệt bias hằng theo từ nhưng cũng dùng thêm thông tin hình khác. Đây không phải bằng chứng riêng cho bias. Khi đòi cùng từ đầu DD chỉ còn 143 / 205 neo, DD vẫn hơn posterior 8,19 / 12,71 điểm. Hình học đổi khi đo cosine sau softmax, thứ hạng từ trong từng truy vấn vẫn giữ. Không suy ra hạ nhiệt độ sẽ giúp mAP. Loại trung bình patch. Cần đánh giá một cơ chế đơn ảnh trên cả ca đã đúng. Xem [bảng](results.csv).

Tái lập sau P448 bằng start449.py geom449a, chờ hai encoded.json rồi chạy launch.py, fetch.py, report.py. Chỉ phân tích liên ảnh trong evaluator. Không đọc TU.
