# P417 · Cùng dự đoán từ đầu, khác danh sách đi kèm

Hậu kiểm có nhãn P416. Ghép từng cặp sketch khác lớp cùng từ đầu DD và cùng dải hạng 33–512 hoặc ngoài 512. Cả bốn cách đọc đều trượt 32. Hai danh sách đều thiếu cả hai tên thật. Với mỗi danh sách, dùng nhãn chọn từ trên nửa gallery rồi đo AP nửa kia, đổi vai và lấy trung bình. Cùng từ đầu nên chỉ 31 từ còn lại thay đổi khi hoán đổi danh sách.

|Chỉ số chẩn đoán|Ext-1|Ext-2|
|---|---:|---:|
|Sketch được ghép|1733/3253|1970/3910|
|Cặp không thứ tự|4000|4179|
|Giữ danh sách|49,112|59,224|
|Đổi danh sách|34,840|46,963|
|Chênh AP, jackknife lớp|+14,272 [8,626, 19,918]|+12,261 [7,005, 17,517]|
|Chênh AP, bootstrap Bayes lớp|+14,272 [10,216, 18,901]|+12,261 [8,878, 16,348]|

Dữ liệu ủng hộ việc 31 từ mang thông tin gắn với lớp khi từ đầu giống nhau. Chưa chứng minh có thể đọc tín hiệu này không nhãn. Mỗi cặp một trọng số, cùng sketch có thể xuất hiện nhiều lần. Độ phủ chỉ 53,3% và 50,4%. Không so các AP này với mốc 80. Tái lập bằng report.py sau P301, P302, P376. Xem matched.csv.
