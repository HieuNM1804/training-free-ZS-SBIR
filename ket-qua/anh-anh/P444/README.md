# P444 · Từ đứng đầu có cần thiết cho lỗi đồng thuận?

Giữ DD, 32.875 từ, β 90 và mọi photo. Đặt một tọa độ phía sketch bằng 0. Lỗi DD được tính khi ít nhất một photo sai có điểm KD cao hơn mọi photo đúng. Nhóm P442 đòi một ảnh sai trong 200 ảnh đầu DD đồng thời thỏa điều kiện ở cả bốn đầu đọc P376. Bootstrap ghép theo lớp 10.000 lần seed 42.

|Đại lượng|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,251190|74,526757|
|Bỏ từ đầu|73,828014|73,487634|
|Δ và CI 95%|−2,423 [−4,373, −0,879]|−1,039 [−2,634, 0,174]|
|Bỏ từ hai|75,707259|74,238724|
|Bỏ từ đầu, số hết lỗi DD / mới mắc|267 / 683|457 / 529|
|Hết lỗi DD trong nhóm P442|77/2.187|125/2.662|
|Trần chọn DD, bỏ từ đầu hoặc từ hai theo nhãn|76,844487|76,255732|

Trong P442, bỏ từ đầu hơn bỏ từ hai +0,565 [0,349, 0,812] / +1,352 [0,581, 2,654] AP. Tuy vậy, chỉ giải quyết 3,52% / 4,70% lỗi của nhóm. Trần có nhãn chỉ giới hạn ba lựa chọn trên, không phải kết quả suy luận. DD khớp P376 từng AP. So với P301, truy vấn 9594 theo chỉ số từ 0 ở Ext-2 đổi chỗ hai từ đầu, ngoài nhóm P442. Hậu kiểm loại dòng này vẫn giảm 1,039 điểm. Báo cáo chính giữ mọi truy vấn.

Chạy launch.py, fetch.py, report.py và sensitivity.py sau P301, P376, P442. [Số liệu](results.csv) và [độ nhạy](sensitivity.csv).
