# P489 · Vì sao P488 giảm mAP?

Mẫu 40 mỗi lớp seed 42. Khớp từng AP của cả ba cấu hình trong P488. Đổi chéo thứ tự từ và dãy xác suất giữa hai cấu hình, lấy đóng góp Shapley hai yếu tố. Đơn vị điểm mAP trên toàn mẫu.

|Đại lượng|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Thay đổi tổng|−1,137|−1,813|
|Thứ tự từ|−1,030|−1,664|
|Dãy xác suất|−0,107|−0,149|
|Đóng góp nhóm hạng 33–512|−0,645|−0,741|
|Mức lấy lại khi biết nhãn và trả xác suất tên đúng về DD|+0,975 [0,413, 1,611]|+0,882 [0,372, 1,543]|

CI 95% ghép cụm lớp, 10.000 lượt. Phép trả xác suất và chia nhóm dùng nhãn chỉ để chẩn đoán. Đây là phân rã mức giảm của P488. Không suy ra nâng hạng mọi từ có ích hoặc các tỷ lệ này áp dụng cho DD gốc. Dùng P488, chạy run.py launch, run.py check, report.py và strata.py. [Phân tầng](strata.csv) và [thứ tự](effects.csv).
