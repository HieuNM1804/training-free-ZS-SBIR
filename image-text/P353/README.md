# P353 · Cố định xác suất của tên đúng

Đây là chẩn đoán dùng nhãn. Trong DD và 22 can thiệp của P350, chỉ xét trạng thái giữ nguyên việc tên đúng có mặt hay vắng trong top 32. Chọn trạng thái bằng AP trên một nửa gallery theo lớp, kiểm tra nửa kia rồi đảo chiều. AP@all Ext-1, AP@100 Ext-2 trên nửa gallery. Không tuyên bố độc lập vì có thể có ảnh trùng. Mọi photo đều được chấm.

Với lớp có tên trong từ điển, mức thay đổi AP khi đặt lại xác suất tên đúng bằng DD và chỉ thay phân bố có điều kiện còn lại là +7,932 [6,076, 10,149] trên 920 sketch Ext-1 và +11,052 [8,578, 13,608] trên 720 sketch Ext-2. Trên hai nửa, phân rã Shapley của phân bố còn lại là +7,778 và +11,134 trên tổng +10,027 và +12,584. Cố định xác suất không cố định hạng tên thật. Lựa chọn vẫn dùng nhãn. Không suy ra một bộ chọn không nhãn có thể đạt các mức này.

Trên toàn gallery và chọn bằng nhãn trên chính gallery đó, đầu mút P350 khớp cả 42.320 AP. Lựa chọn tối đa hóa AP có ràng buộc ban đầu thêm ròng 23,43 và 29,12 photo đúng vào top 200. Ext-2 có 17/623 ca AP trên 95 nhưng P@200 dưới 5. Đây là kiểm tra riêng cho lựa chọn trước khi đặt lại xác suất. Xem precision.csv.

Tái lập ở thư mục gốc với PYTHONPATH như P349. Cần P308 wrong308a, P350 residual350a và P351 recovery351a trên Kaggle. Chạy launch.py rồi report.py và precision.py. Kết quả có sẵn trong hai tệp npz. CI95 ghép theo lớp, 10.000 lần seed 42.
