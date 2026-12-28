# P400 · Tín hiệu khi đọc lại cùng 49 patch

Đã đối chiếu SHA, toàn bộ hạng tên từ P376 và hạng DD trên các từ chẩn đoán P399. Cặp ghép theo hạng DD ngoài 512 giữ nguyên từ P399. Xác suất thắng đo tần suất cùng từ xếp cao hơn trên sketch đúng lớp so với khác lớp, hòa nửa. CI 95% có điều kiện theo lớp đích, 10.000 lần seed 42. Đây là chẩn đoán có nhãn, không phải điểm truy hồi.

|Thước đo (%)|Ext-1, 1922 ca ghép|Ext-2, 2364 ca ghép|
|---|---:|---:|
|DD|51,32|50,56|
|Query tự nhiên 49 patch|62,63 [58,92, 66,45]|60,86 [53,00, 68,59]|
|Tự nhiên 49 trừ DD|+11,30 [7,55, 15,13]|+10,31 [2,46, 17,99]|
|Tự nhiên 49 trừ đường dấu chấm|+12,81 [6,84, 18,66]|+7,54 [−1,09, 17,67]|
|Query tự nhiên trừ cố định khi giữ CLS|+8,69 [4,63, 13,15]|+12,62 [7,39, 20,64]|

Ngoài pilot, tự nhiên 49 trừ DD là +11,34 / +10,52. Chưa xác nhận ưu thế so với đường dấu chấm trên cả hai. Vì đã ghép theo DD, mọi cách đọc tương quan nhưng khác DD đều có thể tận dụng sai số của DD. Kiểm tra đối xứng trước khi quy kết cho query. Xem specificity.csv. Chạy launch.py, fetch.py và report.py sau P376 và P399.
