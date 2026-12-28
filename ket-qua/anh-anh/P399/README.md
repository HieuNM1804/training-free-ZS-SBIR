# P399 · Kiểm tra tín hiệu riêng sau ghép hạng của cùng từ

Đã xác nhận hạng đúng DD của 14.179 / 12.694 sketch trùng P376, SHA của ma trận đầu vào trùng và top 32 đường gián tiếp trùng từng ô trên mẫu P398. Chỉ ghép mẫu sau suy luận. Với từng tên đúng ngoài 512, lấy tối đa 10 hạng DD gần nhất của cùng tên trên sketch khác lớp cũng ngoài 512, giữ đồng hạng, tỷ số tối đa 1,05. CI 95% ghép cụm lớp đích, 10.000 lần seed 42, cố định đối chứng. Đơn vị của hai cột cuối là điểm phần trăm và phần trăm.

|Mẫu|Ghép được / đủ điều kiện|Vào 32 trong nhóm ghép / kỳ vọng|Chênh tỷ lệ|Xác suất thắng hạng, hòa nửa|
|---|---:|---:|---:|---:|
|Ext-1 ngoài pilot|1788/1797|117 / 111,61|+0,30 [−0,44, 1,16]|49,53 [44,50, 54,17]|
|Ext-2 ngoài pilot|2204/2209|127 / 164,93|−1,72 [−4,83, 1,83]|52,98 [45,03, 59,37]|
|Ext-1 đủ|1922/1929|131 / 120,97|+0,52 [−0,32, 1,53]|49,82 [44,92, 54,44]|
|Ext-2 đủ|2364/2369|138 / 166,79|−1,22 [−4,08, 2,13]|53,33 [45,39, 59,51]|

Không tái lập mức tăng riêng của đường gián tiếp. Thống kê đếm lượt đưa tên vào 32 thô có thể tăng ngay khi không có bằng chứng rõ về phân biệt đúng vật trong nhóm này. So sánh này không loại trừ tín hiệu ở hạng khác. Hai split dùng phát triển. Đây là chẩn đoán về từ, không chấm mAP mới. Tái lập bằng launch.py, fetch.py và report.py sau P376, P398.
