# P424 · Cùng từ đứng đầu và độ tin cậy tương đương

Giữ các điều kiện P417, thêm giới hạn tỷ số xác suất từ đầu ≤1,05. Chỉ dùng ghép cặp khi chẩn đoán. Hai sketch khác lớp, thiếu cả hai tên thật trong 32 từ, cùng từ hạng 1 và cùng nhóm hạng tên thật. So AP khi giữ và khi đổi 31 từ đi kèm. Mỗi cặp có trọng số bằng nhau. Dùng hai nửa gallery P302, không so với mAP toàn gallery.

|Đại lượng|Ext-1|Ext-2|
|---|---:|---:|
|Số cặp|110|136|
|Sketch được ghép|196/3.253|231/3.910|
|Chênh AP với lựa chọn dùng nhãn nửa kia|+14,516 [6,107, 22,925]|+11,511 [3,745, 19,277]|
|Chênh AP khi chọn đều trong 31 từ|+3,860 [1,106, 6,614]|+3,889 [0,531, 7,248]|

CI 95% jackknife bỏ từng lớp cả hai đầu cặp. Bootstrap Bayes lớp 10.000 lượt seed 42 cũng cho cận dưới dương ở hai hàng trên. Độ phủ chỉ 6,03% / 5,91%. Riêng nhóm ngoài 512, cả hai CI jackknife chạm 0 ở mỗi split. Không suy rộng sang toàn tập hay coi đây là thuật toán chọn từ. Chênh lệch trên là so với đổi chéo danh sách, không phải so với DD.

Tái lập bằng launch.py, fetch.py, report.py sau P301, P302, P308, P376. Xem matched.csv.
