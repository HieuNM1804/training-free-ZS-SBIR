# P482 · Kiểm tra đổi chéo giữa các bản vẽ cùng nguồn

Mỗi bên của một xung đột có hai bản vẽ thay thế cùng nguồn. Một bản xếp tên đúng trong 32, một bản sau 512. Giữ lại cặp có thể đổi phần trực giao với hướng tên mà cả hai vẫn đúng nhóm ban đầu. Sau đó đo chênh lệch xác suất xếp đúng biên hai từ ngoài tên lớp, tính trên bản vẽ gốc của hai nhóm. Dùng nhãn và quan hệ nguồn chỉ hậu kiểm. Không chấm mAP.

|Phép đo|Ext-1|Ext-2|
|---|---:|---:|
|Số neo so với P480|836/927|959/1.112|
|Số xung đột|84.557|81.809|
|Chênh trước bỏ hướng tên|20,05|17,38|
|Chênh sau bỏ hướng tên, CI 95%|14,63 [13,48, 15,97]|12,99 [11,55, 14,16]|
|Khoảng khi bỏ từng lớp ở cả hai phía|13,99–15,64|12,35–13,61|

Đơn vị điểm phần trăm, bootstrap lớp neo 10.000 lần seed 42, giữ đối tác cố định. Điều kiện này hạn chế một dạng thiên lệch do chọn hạng. Chưa xác định quan hệ nhân quả hay vị trí layer. Phần trực giao có thể chứa tín hiệu nhờ từ liên quan hoặc thông tin khác về chất lượng bản vẽ. `independent.py` liệt kê trực tiếp cặp để kiểm tra hai mức lọc, hai phép chiếu, hai nhóm, hai split. Khớp 16 số gốc dưới 1e−8. Dùng P479, P481, `run.py launch`, `run.py check`, `report.py`, `independent.py`. [Bảng](cross.csv).
