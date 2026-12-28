# P523 · Khi từ đứng đầu giống nhau

Trong toàn tập DD có 8.121/14.179 và 8.402/12.694 sketch có cả đối chứng cùng lớp khác nguồn và khác lớp với cùng từ đầu. Tính tỉ lệ chấm cao hơn cho đối chứng cùng lớp theo từng neo, sau đó trung bình các neo. CI 95% ghép theo lớp neo 10.000 lượt seed 42 với tập đối chứng cố định. Chỉ hậu kiểm. Điểm ảnh được tính với DD cố định. Vector log xác suất sau trừ trung bình bằng logit trừ trung bình theo từng truy vấn.

|AUC (%)|Ext-1|Ext-2|
|---|---:|---:|
|Logit trừ trung bình|80,233|73,310|
|Xác suất|74,811|69,462|
|Điểm trên gallery|74,088|72,237|
|Logit trừ xác suất|5,421 [1,250, 9,059]|3,847 [1,397, 6,312]|

Không đạt điều kiện >5 điểm ở cả hai. So sánh cosine thay đổi theo hệ tọa độ, không hàm ý mất thông tin hay tăng mAP nếu bỏ softmax. Xem effects.csv, checks.json. Chạy run.py launch, run.py check và report.py sau P291, P301, P308, P350 và P351.