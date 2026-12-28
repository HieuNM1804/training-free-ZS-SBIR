# P369 · Bao nhiêu lợi ích đến từ quyền chọn bằng nhãn?

Chẩn đoán, không phải phương pháp. Đầu mút P354 tái lập chính xác từng sketch. Cùng 22 lựa chọn và DD, bảo toàn Gram tới sai số dưới 0,00002. Chọn bằng AP có nhãn trên một nửa gallery, đổi thứ tự và giữ xác suất của tên thật cùng dãy xác suất DD trên nửa kia. Đánh giá 920 / 720 sketch có tên, @all / @100. Các bản trùng được giữ. Hai nửa không đảm bảo độc lập.

|Chênh AP so với DD|Ext-1|Ext-2|
|---|---:|---:|
|Ngắt thật|+7,338|+10,150|
|Phản xạ|+5,466|+8,216|
|Quay ngẫu nhiên|+5,055|+8,368|
|Quay bảo toàn 32 logit DD|+5,952|+9,148|

Ngắt thật trừ quay ngẫu nhiên +2,283 [1,168, 3,443] / +1,782 [0,816, 2,792]. So với phản xạ +1,871 [0,565, 3,280] / +1,934 [0,884, 2,994]. So với quay bảo toàn top 32 +1,386 [0,348, 2,474] / +1,002 [−0,259, 2,159]. CI 95% lấy mẫu lại các lớp ghép cặp 10.000 lần. Chưa có bằng chứng ổn định về phần ngoài không gian 32 từ. Số trạng thái giữ nguyên bit trúng tên khác nhau, và tên chưa bị giữ cố định trong bước chọn. Cần kiểm soát cả hai. Chạy launch.py, fetch.py, report.py cùng môi trường P353.
