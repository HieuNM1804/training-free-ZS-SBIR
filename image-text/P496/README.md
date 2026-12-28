# P496 · Mất điểm ở đâu khi bỏ MLP cuối?

Khóa trước ba yếu tố gồm thứ tự 32.875 từ, xác suất hạng 1 và phân bố có điều kiện sau hạng 1. Tính Shapley trên đủ 8 phép thay thế giữa DD và P495 bỏ MLP có chuẩn hóa lại. Hai đầu mút trùng từng AP với P495. 1.000 / 840 sketch và gallery DD đầy đủ. CI 95% ghép theo lớp, 10.000 mẫu seed 42 trong order.csv. Phân nhóm theo dự đoán sau can thiệp chỉ để phân bổ điểm.

|Điểm đóng góp|Ext-1|Ext-2|
|---|---:|---:|
|Thứ tự|−0,430|+0,008|
|Khối lượng hạng đầu|+0,208|−0,135|
|Phân bố đuôi|+0,156|−0,523|
|Tổng|−0,065|−0,649|

Xác suất trung bình hạng 1 đổi từ 11,49% lên 23,96% và 9,74% lên 20,17%. Xác suất cộng dồn 32 hạng đầu tăng từ 36,02% lên 61,55% và 32,22% lên 58,98%. Phần trật tự của nhóm mới trúng tên đóng góp +0,374 / +0,643 điểm vào toàn mẫu. Không thể quy toàn bộ cho cân chỉnh nhiệt độ. Chạy run.py launch, run.py check, report.py cùng cache như P495.