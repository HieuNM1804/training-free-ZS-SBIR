# P446 · Độ tin cậy của chuyển động trong không gian CLIP

Loại theo [kế hoạch](plan.md). Một ảnh RGB, các trạng thái ngắt bên trong P351, β=90, 32.875 từ, photo DD và dot. Mẫu P350 trên đủ gallery. CI ghép theo lớp 10.000 lượt seed 42.

|Phép đọc|Ext-1 @all, 1.000|Ext-2 @200, 840|
|---|---:|---:|
|DD|76,423|74,508|
|Metric P446|66,166|66,047|
|Chênh và CI 95%|−10,257 [−13,625, −7,228]|−8,462 [−12,809, −4,380]|
|Tiếp tuyến|76,592|74,749|
|Bán kính|73,692|74,843|
|Tráo trục|76,174|74,470|
|Phản xạ|76,455|74,359|
|Đẳng hướng|76,326|74,672|

Trong 113 / 110 ca P445 đã chứng minh một từ không đủ, AP tăng 3,096 / 6,289 điểm, chỉ đóng góp +0,350 / +0,824 vào trung bình mẫu. 842 / 676 ca ngoài P442 đóng góp −10,643 / −8,716 điểm. Nhóm được xác định bằng nhãn sau chấm, không dùng để chọn phương pháp. Không điều chỉnh cường độ hoặc thêm nhánh.

Dùng launch_metric.py, fetch_metric.py, report.py, groups.py với P350, P351, P442, P445. Hai lượt đầu lỗi do tên biến và phạm vi biến lúc lưu. Xem failure.log, failed_save.log. Bản metric.py chỉ sửa mã chạy và lưu, giữ nguyên công thức. Kiểm tra Woodbury bằng giải trực tiếp trên 128 từ thuộc ba truy vấn đầu mỗi split sai dưới 5e−14, AP DD trùng từng truy vấn. [Khóa](metric_lock.json), [điểm](scores.csv), [nhóm lỗi](groups.csv).
