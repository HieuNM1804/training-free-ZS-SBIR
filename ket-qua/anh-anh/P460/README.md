# P460 · Khoảng cách logit và hạng trong phép chọn giữa hai tên

Chỉ hậu kiểm trên cùng neo P449, không dùng thêm ảnh hoặc nhãn trong retrieval. Chênh log xác suất DD là chênh logit vì hai từ có chung mẫu số. Tái lập tỷ lệ trực tiếp và ghép P449 với sai số từng neo dưới 0,000005 điểm phần trăm. Tích chéo xác suất và tổng hiệu log cho cùng phán quyết.

|Tỷ lệ chọn đúng, %|Ext-1|Ext-2|
|---|---:|---:|
|Số neo|734|817|
|Có sẵn hai tên, một sketch|79,44|79,25|
|Trừ trung vị trên sketch ngoài cả hai lớp|80,42|80,74|
|Chênh và CI 95%|+0,98 [−7,19, 6,48]|+1,49 [−7,87, 6,62]|
|Gán hai tên cho hai sketch bằng logit|88,54|88,74|
|Hơn ghép bằng log hạng, điểm phần trăm|+4,70 [3,84, 5,56]|+3,57 [2,88, 4,45]|

Loại giả thuyết trừ độ khó cố định theo tiêu chí P459. Hai sketch có thể cho khác biệt về độ lớn ngay cả khi cùng thứ tự hai từ. Độ lớn hữu ích trong bài toán ghép này. Không suy ra một sketch tự xác định được hai tên cần so hay đạt 88 mAP. Hai split phát triển, bootstrap cố định đối thủ theo lớp neo 10.000 lần seed 42. Chạy launch.py, fetch.py rồi test.py với P308 đã khôi phục và P459. [Kế hoạch](plan.md) · [Điểm](scores.csv).
