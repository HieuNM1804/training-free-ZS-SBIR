# Bất đối xứng tập trung ở phần chọn vị trí của attention

18/12/2026 · research/naming-route-decomposition trên e04f01ef40504c31c564b8cfdf6853175ac83488 · CPU từ dữ liệu T4 · Sketchy Ext‑1 phát triển. [Kế hoạch sau quan sát ban đầu](route_asymmetry-plan.md) · [Thống kê](route_totals.npz) · [CPU](../../../experiments/ext1_pair_replay/route_asymmetry_report.py) · [Bảng](route_asymmetry.txt)

Với 25 lớp cân đều, mức cải thiện của truy vấn cố định trong [phép dự báo tên ở miền kia](route_transfer.md) lớn hơn khi đọc photo. Để tách ảnh hưởng của cách chọn vị trí, đo chênh F so với N hai lần. Lần đầu dùng toàn bộ tổng các value theo attention. Lần thứ hai chỉ dùng phần vượt lên so với trọng số đều 1/49, trừ ngay trên trọng số từng head trước khi chuẩn hóa vector. Mỗi số đo đều từ cùng một ảnh RGB với tiền xử lý chuẩn của CLIP, không ghép đặc trưng hay điều chỉnh điểm truy hồi.

| Chênh dự báo khi dùng truy vấn cố định | Sketch đầu vào | Photo đầu vào | Photo trừ sketch, CI95 |
|---|---:|---:|---:|
| Toàn bộ thông điệp patch |0,0676|0,1083|0,0407 [−0,0022, 0,0822]|
| Phần chọn vị trí |0,1030|0,2374|0,1344 [0,0773, 0,1979]|
| Phần chọn vị trí trừ toàn bộ |0,0354|0,1292|**0,0937 [0,0584, 0,1324]**|

Chia chênh ở dòng hai cho chỉ số F trừ U của từng miền, tỷ lệ là 20,67% trên sketch và 39,82% trên photo. Độ lệch 19,15 điểm phần trăm [10,87, 27,61] thuộc **tỷ lệ giữa các chỉ số dự báo**, không phải phần trăm độ chính xác hoặc mAP. Với dòng đầu, hai tỷ lệ là 13,23% và 16,89%, chênh [−2,91, 9,96] còn chứa 0. Do thang dự báo khác nhau giữa hai miền, phép chia này chỉ là kiểm tra độ nhạy.

Tương tác ở dòng ba vẫn dương khi trừ tâm đầu đọc của từng miền, 0,0606 [0,0313, 0,0903]. Khi tách hai tập tên O và E, tương tác trước trừ tâm lần lượt là 0,1365 [0,0763, 0,2013] và 0,0737 [0,0542, 0,0945]. Tất cả dùng cùng 5.000 lượt bootstrap ghép theo 25 lớp, seed 42. Đây là phân tích hậu nghiệm.

Vì các phần được chuẩn hóa riêng và phép lấy dấu phi tuyến, không thể quy tương tác này cho một thành phần cộng của mAP. Không biết patch nào nằm ở foreground hay background. Ảnh đích dùng để đánh giá Y cũng khác khi đảo miền. Kết quả ủng hộ kiểm tra riêng con đường từ CLS đến phân bố vị trí trong photo. Không đủ để mặc định bỏ đường CLS hoặc đồng nhất hiệu ứng với ảnh hưởng của texture.
