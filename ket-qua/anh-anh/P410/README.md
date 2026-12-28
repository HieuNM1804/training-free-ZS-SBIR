# P410 · Khi giữ dự đoán và đổi ngưỡng chấm

Hậu kiểm P376 trên 14.179 / 12.694 sketch. Mỗi ô là mức thay đổi của query tự nhiên đọc 49 patch so với DD trên cùng sketch và gallery. Chỉ @all Ext-1, @200 Ext-2 là benchmark. CI 95% ghép theo lớp 10.000 lượt seed 42.

|Chênh lệch|Ext-1|Ext-2|
|---|---:|---:|
|mAP@all|+0,191 [−0,634, 1,067]|+0,265 [−0,957, 1,465]|
|mAP@200|+1,046 [0,131, 2,086]|+0,795 [−0,673, 2,177]|
|Mức tăng ở @200 trừ mức tăng ở @all|+0,855 [0,459, 1,302]|+0,530 [0,063, 0,928]|

Khoảng cách quan sát giữa hai mức tăng chính thức là +0,604 điểm. Phân rã đối xứng cho +0,692 do ngưỡng chấm và −0,088 do đổi split. Kiểm tra độ nhạy bằng bootstrap Bayes 10.000 lượt gán cùng trọng số cho các lớp chung cho khoảng 95% [0,361, 0,992] và [−1,664, 1,407]. Không quy chênh lệch này cho khả năng tổng quát hóa. Các điểm chéo chỉ để chẩn đoán. Tái lập với report.py và cut.csv.
