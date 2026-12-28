# P550 · Tên lớp tác động khi chọn hay khi chấm?

Đánh giá hậu kiểm trên 136 / 145 sketch có tên đúng ở hạng 33–512. Cố định 32 đề xuất không gồm tên đúng. Chọn theo AP ở một nửa gallery, chấm trên nửa còn lại rồi đảo vai. Giữ lựa chọn khi chỉ đổi cách chấm, giữ cách chấm khi chỉ đổi tiêu chí chọn. Trung bình các trường hợp hòa. Bootstrap ghép theo lớp 10.000 lượt, seed 42.

|Mức giảm AP|Ext-1|Ext-2|
|---|---:|---:|
|Giấu tên khi chọn|1,690 [0,530, 3,190]|1,363 [−0,154, 4,482]|
|Giấu tên khi chấm|11,932 [6,133, 19,638]|8,178 [2,075, 18,197]|

Chưa xác nhận điều kiện chính về phụ thuộc khi chọn ở cả hai split. Việc loại tọa độ không ẩn nhãn dùng chấm AP. Không dùng kết quả để suy luận. Xem factorial.csv và chạy report.py sau P549 và P540.