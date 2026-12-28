# P404 · Tách thay đổi hạng và hình dạng phân bố

Hậu kiểm trên đúng 2.137 / 2.388 sketch P403. Cả hai cách đọc đều xếp tên đúng ngoài top 32, ít nhất một cách xếp trong 512. Không dùng các tổ hợp có nhãn khi suy luận. Chấm theo KD-SBIR với photo DD và dot. Báo đóng góp vào mAP trên toàn bộ từng tập, đặt 0 ngoài nhóm. CI 95% ghép theo lớp, 10.000 lần seed 42.

Với q(t) là xác suất ở hạng t trong dãy đã sắp giảm dần, hoán đổi riêng dãy q và hạng của tên thật giữa DD và natural49. Chia đều tương tác giữa hạng và dãy q trong mỗi ngữ cảnh của các từ còn lại, rồi lấy trung bình hai ngữ cảnh. Tổng hai phần khớp hiệu ứng a ở P403 trên từng sketch tới 1e−9 điểm AP.

|Thành phần|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Hạng|+0,378 [0,147, 0,634]|+0,454 [0,141, 0,875]|
|Dãy xác suất tại hạng cố định|−0,021 [−0,046, −0,0002]|−0,031 [−0,075, 0,005]|
|Hạng trừ dãy xác suất|+0,398 [0,157, 0,670]|+0,484 [0,155, 0,937]|
|Tổng cho xác suất tên đúng|+0,357|+0,423|

Ủng hộ thay đổi thứ tự từ trong nhóm này. Nhóm được định nghĩa sau khi đã quan sát hai đầu ra. Phân rã không chứng minh quan hệ nhân quả của query, không suy ra hiệu quả ở nhóm khác và không phải gain của thuật toán mới. Tái lập bằng launch.py, fetch.py và report.py sau P376 và P403. Xem parts.csv.
