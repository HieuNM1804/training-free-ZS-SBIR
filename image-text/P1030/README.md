# P1030 · Giới hạn của việc chọn riêng hai phần phân bố từ

Hậu kiểm có nhãn trên toàn bộ truy vấn Ext-1 và Ext-2. P1028 thay query F49 của sketch bằng N49, giữ photo F49. Với mỗi sketch, lấy AP cao nhất trong bốn cách chọn xác suất tên và phân bố có điều kiện của phần còn lại. Hai tổ hợp dùng nhãn không hợp lệ để suy luận. Khi không có ánh xạ tên, hai lựa chọn bổ sung trùng hai đầu mút.

|Ext|Đối chứng|Điểm|CI 95%|
|---|---|---:|---:|
|1|DD|76.25119|[71.3543, 80.8707]|
|1|P376|76.44222|[71.8939, 80.6938]|
|1|name|76.84162|[72.0917, 81.2390]|
|1|rest|76.01010|[71.3278, 80.4518]|
|1|best_two|77.77596|[73.2377, 82.0184]|
|1|best_four|78.01805|[73.5054, 82.2308]|
|1|four_minus_two|0.24209|[0.1578, 0.3365]|
|1|four_minus_N49|1.57583|[1.2590, 1.9671]|
|1|name_minus_DD|0.59043|[0.0430, 1.1662]|
|1|rest_minus_DD|-0.24109|[-0.6740, 0.2267]|
|2|DD|74.52677|[67.5762, 80.9111]|
|2|P376|75.32191|[67.9834, 81.7976]|
|2|name|75.28791|[68.3875, 81.5472]|
|2|rest|74.71579|[67.3230, 81.3037]|
|2|best_two|77.19208|[70.4636, 83.1780]|
|2|best_four|77.42428|[70.7022, 83.4247]|
|2|four_minus_two|0.23220|[0.1459, 0.3264]|
|2|four_minus_N49|2.10237|[1.3518, 3.0530]|
|2|name_minus_DD|0.76113|[0.2672, 1.3727]|
|2|rest_minus_DD|0.18902|[-1.1172, 1.3366]|

Cận của đúng bốn lựa chọn là 78,01805 / 77,42428. Chọn giữa hai đầu mút tái hiện P406 query49 với sai lệch dưới 0,00001 điểm. Cho phép tách riêng hai phần chỉ thêm tối đa 0,24209 / 0,23220 điểm trung bình so với lựa chọn tốt nhất giữa hai đầu mút. Bác bỏ khả năng đạt 80 với họ hữu hạn này. Không giới hạn cách biểu diễn khác hoặc trọng số liên tục.

[Thiết kế](plan.md) · [Bảng](results.csv) · [Mã](report1030.py). Chạy trên kết quả từng truy vấn của P1028. Không thêm lượt GPU. Bootstrap ghép lớp 10.000, seed 42. Hai split đều là tập phát triển.
