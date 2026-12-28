# P540 · So sánh cùng ID từ giữa hai nửa gallery

Chấm hai chiều với cùng phép chia như P302, giữ nguyên ảnh trùng, 1.000 / 840 sketch. Chỉ dùng AP nửa thứ nhất để chọn một ID, sau đó đọc cả hai cách ở ID đó trên nửa kia. Đảo hai nửa, lấy trung bình theo sketch. Loại đề xuất trùng tên lớp trong hai dòng chính. Từ thật vẫn có trong từ điển. Không dùng số này làm benchmark.

|Tiêu chí chọn bằng nhãn|Δ attention so với dùng một từ, Ext-1|Ext-2|
|---|---:|---:|
|Theo AP của từ|−1,695 [−3,584, 0,020]|−2,971 [−6,137, 0,017]|
|Theo AP của attention|+8,049 [5,420, 10,776]|+12,800 [8,706, 17,246]|

Chiều lợi thế phụ thuộc tiêu chí chọn. Điều kiện chính yêu cầu thắng cả hai split không đạt khi chọn theo từ. Khi chọn theo P538 không sử dụng nhãn và giữ đủ từ, chênh +12,633 / +16,935 so với một từ. Vẫn thua DD theo P538. Các AP đầy đủ trùng P539, ID cùng tập P301. Sáu vị trí khác thứ tự trong ba sketch Ext-2. Dùng chính ID do P540 đề xuất để tra P302. Tỉ lệ hòa cao ở Ext-2. Báo cáo tại cross.csv, CI ghép theo lớp 10.000 mẫu seed 42. Chạy run.py launch, run.py check và report.py sau P525, P302, P539.