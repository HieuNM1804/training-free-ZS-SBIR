# P459 · Độ khó cố định của cặp tên trên thang log hạng

Chỉ hậu kiểm trên nhóm P449. Mỗi sketch chọn giữa tên thật và tên của một sketch khác lớp có cùng lớp photo sai. Đối chứng dùng thêm thông tin ngoài ảnh, không tham gia retrieval.

|Tỷ lệ đúng, %|Ext-1|Ext-2|
|---|---:|---:|
|Số neo|734|817|
|Chỉ so hạng|79,44|79,25|
|Trừ trung vị ngoài hai lớp|80,11|80,20|
|Chênh và CI 95%|+0,66 [−1,15, 1,93]|+0,95 [−2,23, 2,67]|
|Nhìn thêm sketch đối thủ|83,85|85,17|

Không qua tiêu chí đã đặt. Bỏ pilot còn +0,80 / +0,97 điểm phần trăm. Lượt đầu dùng sai dấu vì m của hàng thứ hai đã đảo vai. Đã sửa, kiểm tra độc lập bằng nhân chéo các hạng nguyên, sai số 0. Tỷ lệ trực tiếp theo từng neo trùng P449 trên tập gốc. Khi loại pilot, đối thủ cũng thay đổi nên dùng kiểm chứng nội bộ. Hai phép so dùng log hạng và logit có thể cho kết quả ghép khác nhau. Không suy ra mọi độ lệch theo từ đều vô ích. Chạy test.py sau P291, P350, P449 và P458. [Kế hoạch](plan.md) · [Bảng](scores.csv).
