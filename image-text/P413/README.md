# P413 · Xác suất tên đúng và các từ cạnh tranh

Đối chứng có nhãn sau khi đã tính riêng hai posterior, trên nhóm P412 giữ được tên trong 32. Hai đầu mút khớp AP từng sketch. Hoán đổi xác suất tên thật a và phân bố có điều kiện của phần còn lại r rồi chia đều tương tác như P403. CI 95% ghép theo lớp, 10.000 lượt seed 42. Các số là thay đổi AP trung bình trong nhóm.

|Thành phần|Ext-1, 641 sketch|Ext-2, 405 sketch|
|---|---:|---:|
|Tên đúng|−1,480 [−2,469, −0,656]|−0,831 [−2,275, 0,099]|
|Các từ khác|−2,585 [−4,218, −1,224]|+0,012 [−1,157, 1,137]|
|Phần khác trừ tên đúng|−1,105 [−2,650, 0,311]|+0,843 [0,155, 1,802]|
|Tổng|−4,065|−0,819|

Trong 237 / 192 ca lên hạng, chênh AP là −2,807 [−5,804, −0,540] / +0,581 [−0,385, 1,521]. Trên Ext-1, −2,649 điểm trong nhóm này đến từ r. Bác bỏ giả thuyết r gây tổn thất lớn hơn a ở cả hai split. Đại lượng phân nhóm được nhận diện hậu kiểm, không dùng khi suy luận. Chạy launch.py, fetch.py, report.py sau P412. Xem mediation.csv.
