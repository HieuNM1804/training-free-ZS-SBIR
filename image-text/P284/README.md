# P284. Định lượng phân tách số ít và số nhiều trong cùng từ điển

Chẩn đoán sau P279. Lấy cặp một đối một cùng gốc theo luật số nhiều tiếng Anh phổ biến trong từ điển CLIP, giữ nguyên phần còn lại. Đo trực tiếp tác dụng khi đồng nhất tọa độ hai hình thái lên cả cặp bị đảo và điểm AP. Phản chứng bằng tráo đối tác, chia căn hai để giữ chuẩn ánh xạ, riêng bỏ vế số ít hoặc số nhiều. Bỏ khi không có tác dụng ổn định theo lớp và không đạt 1,5 điểm ở mỗi split. Đây là đối chứng ngôn ngữ có tính mới thấp. Xử lý hình thái có thể tạo cặp sai như danh từ riêng.

## Thăm dò trên toàn gallery, 40 sketch mỗi lớp

|Split|Phép đọc|mAP|Δ Route|CI 95% cụm lớp|P|Ảnh đúng vào / ra top 200 mỗi truy vấn|
|---|---|---:|---:|---|---:|---|
|1|CLIP|30.605|-46.028|-51.417 tới -40.719|41.79|0.00 / 0.00|
|1|Route|76.633|+0.000|0.000 tới 0.000|81.92|0.00 / 0.00|
|1|collapse|76.647|+0.014|-0.556 tới 0.545|81.73|13.25 / 13.82|
|1|scaled|76.705|+0.072|-0.162 tới 0.309|81.88|9.24 / 9.30|
|1|shuffle|74.782|-1.851|-3.152 tới -0.900|80.26|0.61 / 3.72|
|1|dropSG|74.104|-2.530|-4.948 tới -0.522|79.61|33.87 / 38.97|
|1|dropPL|76.254|-0.379|-0.733 tới -0.011|82.05|11.23 / 10.89|
|2|CLIP|34.949|-37.993|-45.968 tới -29.284|32.74|0.00 / 0.00|
|2|Route|72.941|+0.000|0.000 tới 0.000|71.57|0.00 / 0.00|
|2|collapse|72.507|-0.434|-1.883 tới 0.937|71.05|10.95 / 11.99|
|2|scaled|73.299|+0.357|-0.339 tới 1.263|71.82|7.17 / 6.68|
|2|shuffle|71.803|-1.138|-1.850 tới -0.544|70.10|0.67 / 3.62|
|2|dropSG|72.893|-0.048|-2.107 tới 2.395|71.04|20.88 / 21.94|
|2|dropPL|73.382|+0.440|-0.331 tới 1.197|71.73|10.40 / 10.08|

Loại theo ngưỡng đã ghi. Không chọn lại một đối chứng làm ứng viên.
Xem [bảng số](scores.csv) và [thời gian](runtime.csv). Dùng AP@all và P@100 cho Ext-1, AP@200 và P@200 cho Ext-2. Không dùng TU-Berlin.
