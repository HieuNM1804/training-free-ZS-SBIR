# P411 · Đóng góp của 200 vị trí đầu vào AP toàn tập

Hậu kiểm dự đoán của P376, cố định DD phía photo, đủ gallery 17.100 / 12.552 ảnh. Đã đối chiếu mã kiểm tra của gallery, photo và sketch. Với M ảnh liên quan trong gallery và h ảnh liên quan trong 200 vị trí đầu, H = AP@200 × h/M. Khi h = 0, H = 0. Đặt T = AP@all − H. P376 dùng cùng thứ tự cho cả hai phép tính trong mỗi split. H và T là hai phần của AP@all, vì vậy không thể lấy AP@all trừ thẳng AP@200 để suy ra hiệu quả sau hạng 200.

|Thay đổi từ DD sang natural49|Ext-1|Ext-2|
|---|---:|---:|
|H|+0,281 [−0,008, 0,607]|+0,226 [−0,263, 0,704]|
|T|−0,090 [−0,671, 0,482]|+0,039 [−0,755, 0,813]|
|H + T|+0,191 [−0,634, 1,067]|+0,265 [−0,957, 1,465]|
|AP@200|+1,046 [0,131, 2,086]|+0,795 [−0,673, 2,177]|

Không có bằng chứng ổn định về đánh đổi đầu và đuôi. Chỉ @all cho Ext-1 và @200 cho Ext-2 là chỉ số mục tiêu. Từng chênh lệch dùng bootstrap 95% ghép cụm lớp 10.000 lượt seed 42. Tái lập bằng counts.py với cache P308 trên Kaggle rồi report.py với P376. Tệp counts.json chỉ dùng trong hậu kiểm. Xem parts.csv.
