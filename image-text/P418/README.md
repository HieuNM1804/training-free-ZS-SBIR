# P418 · Tín hiệu của 31 từ đi kèm khi từ đầu giống nhau

Hậu kiểm P417 trên 4.000 / 4.179 cặp khác lớp. Cả hai sketch cùng từ hạng 1, cùng khoảng hạng của tên thật và thiếu cả hai tên trong 32 từ đầu. Chọn từ theo hạng DD trước khi chấm. Lấy trung bình AP của từng từ qua hai nửa gallery P302. Đơn vị là chênh AP giữa giữ và đổi danh sách ở hai đầu cặp. Chỉ dùng cặp và nhãn để phân tích. Không dùng con số này làm mAP của một phương pháp.

|Quy tắc chọn từ|Ext-1|Ext-2|
|---|---:|---:|
|Hạng 1|0|0|
|Hạng 2|+3,238 [1,131, 5,345]|+2,593 [−0,613, 5,799]|
|Kỳ vọng chọn đều hạng 2–32|+3,528 [1,975, 5,081]|+3,901 [2,044, 5,758]|
|Hạng 2 trừ kỳ vọng chọn đều|−0,290 [−2,344, 1,763]|−1,308 [−3,177, 0,560]|
|15 từ đầu trừ 15 từ cuối trong 31 từ|+0,180 [−0,663, 1,023]|−0,389 [−1,153, 0,374]|

CI 95% jackknife bỏ từng lớp ở cả hai đầu cặp. Bootstrap Bayes lớp 10.000 lượt seed 42 cho cùng kết luận về chọn đều và hai tương phản thứ tự. Chưa phát hiện lợi thế ổn định của thứ tự sẵn có. Không suy ra mọi từ tương đương. Cặp ghép bao phủ 1.733/3.253 và 1.970/3.910 sketch khó, mỗi cặp có trọng số bằng nhau. Tái lập bằng report.py sau P301, P302 và P376. Xem matched.csv.
