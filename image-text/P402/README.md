# P402 · Khi nào đổi hạng tên đi cùng cải thiện truy hồi?

Phân rã trên toàn tập P376. So query tự nhiên ở 49 patch với DD. Dùng cùng một photo DD và tích vô hướng. Các nhóm được xác định sau can thiệp theo hạng tên đúng, chỉ dùng để mô tả. Bảng là đóng góp vào chênh mAP toàn tập, tức giữ nguyên mẫu số toàn tập và đặt thay đổi ngoài nhóm bằng 0. CI 95% ghép cặp theo lớp, 10.000 lần, seed 42.

|Hạng của tên đúng|Số sketch Ext-1 / Ext-2|Ext-1 @all|Ext-2 @200|
|---|---:|---:|---:|
|Thiếu tên|1074 / 1630|−0,067|−0,088|
|Cả hai trong 32|8871 / 6169|−0,359|+0,042|
|Mới vào 32|347 / 444|+0,203|+0,308|
|Rời 32|164 / 88|−0,074|−0,057|
|Cùng ngoài 32 và có ít nhất một hạng ≤512|2137 / 2388|+0,357 [0,065, 0,688]|+0,729 [0,204, 1,352]|
|Cả hai ngoài 512|1586 / 1975|+0,131 [0,059, 0,208]|−0,139 [−0,837, 0,301]|
|Tất cả|14179 / 12694|+0,191 [−0,634, 1,067]|+0,795 [−0,673, 2,177]|

Trong nhóm cuối trước dòng tổng, tên lên hạng ở 1384 / 1631 sketch nhưng AP vẫn giảm ở 395 / 644 trong số đó. Chưa có bằng chứng nhất quán trên hai tập về tăng AP ở nhóm này. Đóng góp dương lớn nhất đến từ nhóm vẫn ở ngoài 32. Cần thử giữ cố định xác suất tên đúng để tách thay đổi từ thay thế khỏi việc đẩy chính tên đó. Chạy report.py sau P376, xem ap.csv. Không dùng nhãn trong thuật toán.
