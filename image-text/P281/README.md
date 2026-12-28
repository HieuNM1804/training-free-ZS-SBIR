# P281. Mỗi tên dự báo một phân bố mô tả

P274 và P276 cho thấy có từ hữu dụng bị xếp thấp. P278 điều chỉnh một độ mơ hồ cố định cho mỗi từ đã thất bại. Giả thuyết mới là tính phù hợp của cả tập mô tả mà một vật thể dự đoán được cho sketch quyết định tên nào đáng tin. Khác với P240 lấy trung bình thông điệp, giả thuyết này yêu cầu số hạng entropy có hiệu lực. Giữ nguyên RGB, CLIP, Route, từ điển, beta 90, cách chấm và toàn bộ photo. Đặt A,B là bank drawing,photo, x là sketch đã chuẩn hóa.

C_ij = softmax_j(90 B_i A_j^T), q = softmax(90 x A^T). Thay q bằng softmax_i(-KL(C_i || q)). Có thể tính điểm trước softmax bằng 90 x (C A)^T + H(C). Không học tham số. Nếu C gần đơn vị, không kỳ vọng khác biệt. Đối chứng bỏ entropy, tráo entropy seed 42, cắt đường chéo trước softmax, dùng A thay B. Dự đoán cải thiện AP khi tên đúng có thứ hạng thấp và tên cạnh tranh thiếu mô tả phụ. Bác bỏ cơ chế nếu không hơn đối chứng không entropy, hoán vị hoặc không tăng ổn định theo bootstrap cụm lớp. Chỉ cân nhắc full nếu đạt ngưỡng đã định và chuyển tốt. Phép chiếu KL tự nó là kỹ thuật đã biết, chưa nhận novelty. Không dùng nhãn ở worker.

## Thăm dò trên toàn gallery, 40 sketch mỗi lớp

|Split|Phép đọc|mAP|Δ Route|CI 95% cụm lớp|P|Ảnh đúng vào / ra top 200 mỗi truy vấn|
|---|---|---:|---:|---|---:|---|
|1|CLIP|30.605|-46.028|-51.417 tới -40.719|41.79|0.00 / 0.00|
|1|Route|76.633|+0.000|0.000 tới 0.000|81.92|0.00 / 0.00|
|1|reverseKL|42.338|-34.295|-40.427 tới -28.215|58.20|20.81 / 72.24|
|1|mean|75.075|-1.559|-4.037 tới 0.609|81.04|39.24 / 41.43|
|1|shuffle|71.708|-4.926|-9.055 tới -1.270|76.59|44.40 / 54.85|
|1|noSelf|28.356|-48.278|-53.878 tới -42.724|46.46|17.51 / 94.83|
|1|same|43.413|-33.220|-38.326 tới -28.006|54.04|15.38 / 73.11|
|2|CLIP|34.949|-37.993|-45.968 tới -29.284|32.74|0.00 / 0.00|
|2|Route|72.941|+0.000|0.000 tới 0.000|71.57|0.00 / 0.00|
|2|reverseKL|54.107|-18.835|-26.817 tới -10.472|48.39|25.95 / 72.31|
|2|mean|71.807|-1.134|-5.874 tới 2.901|70.27|28.11 / 30.72|
|2|shuffle|69.748|-3.194|-9.103 tới 1.752|67.57|36.22 / 44.24|
|2|noSelf|44.931|-28.011|-37.275 tới -18.740|38.52|20.83 / 86.94|
|2|same|42.071|-30.870|-37.048 tới -24.751|38.69|15.97 / 81.73|

Loại theo ngưỡng đã ghi. Không chọn lại một đối chứng làm ứng viên.
Xem [bảng số](scores.csv) và [thời gian](runtime.csv). Dùng AP@all và P@100 cho Ext-1, AP@200 và P@200 cho Ext-2. Không dùng TU-Berlin.
