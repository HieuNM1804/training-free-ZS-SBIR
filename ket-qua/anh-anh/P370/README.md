# P370 · Cùng 23 cơ hội và cùng một dãy xác suất

Thí nghiệm có nhãn, chỉ để chẩn đoán. 920 / 720 sketch có tên trong từ điển. Khóa đúng xác suất tên thật và dãy xác suất còn lại trước cả chọn và chấm. Chọn bằng AP trên một nửa gallery rồi chấm @all / @100 trên nửa kia, lấy trung bình hai chiều. Giữ mọi ảnh trùng nên hai nửa có thể liên quan. Cả 4 nhánh dùng DD và 22 lựa chọn. Khi dùng lại chỉ số được chọn tại P369, AP từng sketch khớp hoàn toàn.

|Hướng|Chênh Ext-1|Chênh Ext-2|
|---|---:|---:|
|Ngắt cập nhật|+9,988|+12,895|
|Phản xạ|+7,047|+9,757|
|Quay ngẫu nhiên|+6,745|+10,130|
|Quay giữ 32 logit đầu|+7,720|+11,292|

Hiệu ứng thật so với quay +3,243 [2,173, 4,330] / +2,765 [1,862, 3,654]. So với quay giữ 32 logit là +2,268 [1,367, 3,220] / +1,603 [0,552, 2,597]. Lấy trung bình đều tác động của 22 hướng thật lại cho −6,970 / −5,780 AP. Vì vậy quyền chọn bằng nhãn rất mạnh. Chưa tìm ra cách chọn bằng chính sketch. CI 95% ghép cặp theo lớp, seed 42. Một mẫu quay cho mỗi sketch. Cần kiểm tra thiên lệch do độ lớn thay đổi thứ tự và biến thiên logit. Chạy launch.py, fetch.py, report.py với cùng cache P369.
