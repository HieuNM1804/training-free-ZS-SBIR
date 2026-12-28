# P466 · Cận cho cách chia lại xác suất giữa hai tên

Trên hai split phát triển, giả sử biết tên thật, tên lớp của photo sai mạnh nhất theo DD P462, được phép chọn cách chia lại tổng hai xác suất riêng từng sketch. Mọi tọa độ khác bất biến. Sketch thiếu một tên giữ điểm DD gốc. Không thay photo. Đây là chẩn đoán có nhãn, không phải kết quả của một phương pháp.

|Phạm vi|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD toàn tập P376|76,25119|74,52676|
|Số sketch đủ hai tên|12.143 / 14.179|9.778 / 12.694|
|Cận FP64 P464ap|78,63551|77,16004|
|Cận có sai số FP32 và hòa điểm|78,81069|77,25781|
|Cận chỉ sửa các ca top 1 sai|78,14441|76,77148|

Với mô hình sai số đã khóa, cả hai cận đều dưới 80. Kiểm tra DD và hai đầu đoạn không ghi nhận vi phạm. Đối chiếu KD với DD P376 cho chênh trung bình toàn tập +0,00050 / +0,00032 điểm, lớn nhất trên từng truy vấn 0,10911 / 0,69310. Bootstrap 10.000 lượt theo lớp ước lượng biến thiên của chênh lệch. Kết luận có điều kiện trên các xác suất, lớp đối thủ, phép chấm và sai số đã nêu. Không suy rộng sang sửa nhiều từ hay thay encoder.

Tái lập với P308 và P462 trên Kaggle. Chạy launch.py rồi fetch.py hoặc dùng run_kd.py launch rồi run_kd.py fetch với trợ giúp Jupyter trong .review. Cuối cùng chạy report.py. [Thiết kế](plan.md) · [Kết quả](scores.csv) · [Chứng minh cơ sở](../P464ap/plan.md).
