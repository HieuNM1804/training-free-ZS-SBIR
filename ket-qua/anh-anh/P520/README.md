# P520 · Bằng chứng có điều kiện theo từ đứng đầu

Loại. Trừ thành phần dự đoán tuyến tính của logit theo hướng từ hạng một sau trừ tâm từ điển. Giữ xác suất của từ đứng đầu ban đầu và tính lại phân bố trên các từ còn lại. Phiên bản order chỉ đổi thứ tự phần còn lại. Đây là một phép chiếu tiêu chuẩn, chưa có cơ sở nhận đóng góp mới.

|40 sketch mỗi lớp|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Có điều kiện|72,294|70,655|
|Đổi thứ tự|70,989|68,495|
|Dịch chỉ số hiệu chỉnh|76,281|73,665|

Δ −4,129 [−5,533, −2,752] / −3,853 [−6,224, −1,554]. Vào top 32 thêm 4 / 3, rơi khỏi 319 / 259. Không đưa tên nào từ sau 512 vào. Cả hai thử nghiệm đổi thứ tự và phân bố đều thất bại. Không thể suy rằng thông tin dự đoán được từ hạng đầu là nhiễu. Chạy run.py launch, run.py check, report.py với P308, P350, P351. Xem scores.csv và checks.json. CI 95% ghép lớp, 10.000 lượt seed 42.