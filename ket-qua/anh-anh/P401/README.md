# P401 · Đảo chiều đối chứng chọn mẫu

Hậu kiểm trên nhóm tên đúng xếp ngoài 512 ở cả hai cấu hình. Cùng sketch dương phải có đối chứng theo cả hai chiều và theo trung bình log. Mỗi lần lấy 10 âm gần nhất, giữ đồng hạng ở ranh giới, trong tỷ số 1,05. Bootstrap cụm lớp đích có điều kiện theo các cặp ghép, seed 42, 10.000 lần. Hòa tính 0,5. Báo chênh xác suất thắng natural49 trừ DD, đơn vị điểm phần trăm. Không phải mAP.

|Ghép theo|Ext-1, 1.569/1.586|Ext-2, 1.954/1.975|
|---|---:|---:|
|DD|+10,18 [6,68, 13,45]|+8,48 [0,50, 16,93]|
|Natural49|+0,70 [−2,82, 3,73]|+0,59 [−6,76, 8,53]|
|Trung bình log hạng|+12,49 [5,58, 19,01]|+8,50 [−7,32, 25,43]|
|Trung bình hai chiều|+5,44 [2,14, 8,46]|+4,53 [−3,15, 12,65]|

Khi loại P350, trung bình hai chiều là +5,32 [2,14, 8,20] / +4,23 [−3,57, 12,59]. Bằng chứng phụ thuộc cách chọn đối chứng. Không đủ căn cứ kết luận ưu thế ổn định trên hai tập hoặc nguyên nhân gốc của lỗi truy hồi. Tái lập bằng report.py sau P350 và P400, xem reverse.csv. Tập ứng viên gồm cả ca đồng hạng và điều kiện có đối chứng theo trung bình log cũng được áp dụng cho hai chiều để so cùng mẫu.
