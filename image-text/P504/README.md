# P504 · Tách vai trò từng từ khỏi tương tác của cặp

M(A,B) là chênh cosine giữa hai câu đổi A và B trong cùng quan hệ. Lấy C ở cặp cách 8 cặp trong 16 cặp kề hạng. Tính M(A,B) − M(A,C) + M(B,C). Nếu M(A,B) chỉ là u(A)−u(B) thì biểu thức này triệt tiêu hoàn toàn. C thứ hai lấy từ còn lại của cùng cặp đối chứng. Phần còn lại vẫn có thể chứa tương tác giữa A hoặc B và C. Kiểm tra bằng độ chính xác chọn từ có AP đơn cao hơn trên photo DD ở P302, có trọng số như P435. Đây là chẩn đoán sử dụng nhãn, đơn vị phần trăm. CI ghép theo lớp 10.000 lần seed 42.

|Đo trên mẫu|Ext-1|Ext-2|
|---|---:|---:|
|DD|51.299 [49.831, 52.664]|52.101 [50.502, 53.696]|
|role|48.376 [46.059, 50.656]|48.244 [45.960, 50.312]|
|unary|48.536 [46.777, 50.257]|48.471 [46.235, 50.511]|
|cycle|50.098 [49.000, 51.251]|50.519 [49.448, 51.562]|
|rep|50.532 [49.470, 51.637]|50.893 [49.558, 52.167]|
|next|50.452 [49.232, 51.725]|50.245 [49.149, 51.511]|
|resembles|51.497 [50.800, 52.225]|51.092 [49.620, 52.381]|
|cycle-DD|-1.201 [-3.051, 0.799]|-1.582 [-3.599, 0.376]|
|cycle-next|-0.354 [-2.219, 1.484]|0.274 [-1.336, 1.758]|

Loại vì không đạt ngưỡng 55% đã đăng ký.

Tái lập với cache P351, P308 và P350. Chạy run.py launch, run.py check và report.py. Kiểm tra ID từng từ và câu theo P435. Xem cycle.csv và checks.json.