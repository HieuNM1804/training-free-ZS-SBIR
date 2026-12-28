# P403 · Tên đúng vẫn tác động tới AP khi ngoài top 32

Hậu kiểm có nhãn trên 2.137 / 2.388 sketch đã xác định ở P402. Cả DD và natural49 cùng xếp tên đúng ngoài 32 và ít nhất một hạng không quá 512. Giữ nguyên photo DD, toàn bộ gallery và dot. AP của hai đầu mút khớp P376 trên từng sketch. Hai tổ hợp hoán đổi dùng nhãn ở evaluator, không phải điểm benchmark hay cấu hình triển khai.

Viết vector sketch thành xác suất a của tên thật và (1−a)r cho phần còn lại. Lấy trung bình hiệu ứng khi thay a trước và sau khi thay r, tương tự cho r. Đây là phân rã Shapley hai thành phần. Các giá trị là đóng góp vào chênh mAP toàn tập, đặt 0 ngoài nhóm, CI 95% bootstrap ghép theo lớp, 10.000 lần seed 42.

|Thành phần|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Xác suất của tên đúng a|+0,35675 [0,135, 0,601]|+0,42274 [0,126, 0,818]|
|Phân bố còn lại r|+0,00052 [−0,158, 0,177]|+0,30638 [−0,040, 0,667]|
|r trừ a|−0,35623 [−0,622, −0,101]|−0,11636 [−0,532, 0,287]|
|Tổng nhóm|+0,35726|+0,72912|

Trung vị a tăng từ 0,0464% lên 0,0624% và 0,0470% lên 0,0646%. Bác giả thuyết r đóng góp lớn hơn a trên cả hai tập. Chưa xác định mức tăng có đặc hiệu cho danh từ hay do nhiều tọa độ cùng được tăng xác suất. Tái lập bằng launch.py, fetch.py và report.py sau P376. Xem mediation.csv.
