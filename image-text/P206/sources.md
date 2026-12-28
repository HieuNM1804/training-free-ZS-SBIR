# Cơ sở của P206

P199 đã tráo tọa độ trong một phép chiếu khác. P201 và P203 cho phép đọc qua căn xác suất và vận chuyển dãy logit. P204 và P205 tách tỷ lệ. Ở đây giữ cố định cả ma trận Gram trên hai mẫu text bằng cùng phép trực giao. Không dùng tráo thứ tự từ chung vì đồng hoán vị của hai vector giữ nguyên cosine. Phép thử chưa chứng minh tính mới thuật toán. Code kế thừa P205 9e6635dc, kiểm tra lại P203 2d75effc. Kiểm tra dữ liệu mô phỏng bằng smoke.py trước khi chấm.
