# P419 · Góc khi loại hướng của từ hạng 1

Dùng sketch DD và một từ điển, chọn một trong các từ hạng 2–32 theo cosine sau khi chiếu trực giao sketch và từ lên không gian vuông góc với từ đầu. Bước chọn độc lập từng sketch. Chỉ chấm hậu kiểm trên P302, không dùng nhãn để chọn từ. Cặp và lớp phục vụ chẩn đoán. Không nhận mới cho phép chiếu này.

|Đại lượng|Ext-1|Ext-2|
|---|---:|---:|
|AP chọn một từ trên nhóm khó, trung bình hai nửa|15,857|23,245|
|Chênh so với hạng 2|−2,252 [−4,930, 0,701]|−4,035 [−7,125, −0,949]|
|Lợi thế ghép đúng trừ đổi chéo|+5,019|+4,453|
|Lợi thế đó trừ lựa chọn đều|+1,490 [−1,795, 4,776]|+0,552 [−1,608, 2,712]|
|Lợi thế đó trừ chọn xa từ đầu nhất|−0,896 [−2,132, 0,341]|−2,370 [−4,891, 0,151]|

Loại. Lợi thế ghép đúng có thể tăng vì điểm khi đổi chéo giảm. Không suy ra AP thực tế tăng. Các CI của kiểm tra ghép cặp dùng jackknife lớp ở hai đầu cặp, CI theo sketch dùng bootstrap cụm lớp 10.000 lượt seed 42. Mọi tập ứng viên 32 từ trùng P301, thứ tự khác ở 16 / 30 sketch, từ đầu khác 0 / 1 sketch. Trên nhóm ghép, khác thứ tự 0 / 5, không đổi từ đầu. Điểm hai nửa không phải mAP toàn gallery. Xem matched.csv, single.csv và verification.csv.

Tái lập bằng launch.py, fetch.py, report.py, verify.py sau P301, P302, P350 và P376.
