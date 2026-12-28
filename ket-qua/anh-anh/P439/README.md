# P439 · Cận trên khi giữ mọi thứ tự đồng thuận

Chẩn đoán có nhãn trên toàn tập P376. Mỗi thứ tự được xét phải giữ nguyên mọi cặp ảnh mà cả bốn cách đọc xếp giống nhau sau xử lý hòa theo KD. Không có giả định về cách xếp các cặp khác. [Chứng minh và kế hoạch](plan.md). Cận trên có thể không đạt được. Không diễn giải là mAP của phương pháp.

|Phạm vi cho phép đổi, còn lại giữ DD|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD gốc|76,251190|74,526757|
|Mọi truy vấn|80,853926|83,782471|
|Tên đã có nhưng trượt 32 cả bốn cách đọc|78,732237|80,012567|
|Tên đã có nhưng trượt 32 riêng DD|79,666092|81,246047|
|Tên đã có nhưng trượt 512 cả bốn|76,835319|76,483175|

Giới hạn mức tăng khi chỉ sửa nhóm trượt 32 cả bốn là +2,481 [1,713, 3,339] / +5,486 [3,402, 7,740] điểm, CI 95% bootstrap ghép lớp seed 42, 10.000 lần. Muốn đạt 80 trên Ext-1 cần thay đổi cả thứ tự được đồng thuận hoặc thu thêm ít nhất 1,268 điểm ngoài nhóm này. Không suy ra giới hạn của CLIP với một biểu diễn mới. Trên Ext-2, 393 truy vấn không thể có lượt trúng trong 200 vị trí đầu nếu giữ đồng thuận. Cận toàn tập còn cao hơn mục tiêu ở cả hai split.

Tái lập với cache P376, chạy launch.py, fetch.py, report.py, scope.py và exhaustive.py. Điểm của cả bốn đầu đọc, hạng từ, nhãn và checksum khớp P376. Kiểm tra 685.219 lượt thứ tự và ngưỡng cắt trên ví dụ nhỏ không có vi phạm, 5/1.250 trường hợp cận lỏng. Với AP float32 lưu trên tập thật có vượt cận toán học tối đa 0,000011 điểm ở Ext-2, dưới dung sai 0,0001. [Kiểm tra](checks.json), [cận](bounds.csv), [hậu kiểm phạm vi](scope.csv).
