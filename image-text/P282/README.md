# P282. Leverage của các hướng ở patch embedding trước khi thêm vị trí

Phép thử trên hai tập phát triển. P275 chỉ cân bằng độ dài tổng của token. P260 và P272 gợi ý chi tiết từ phép chiếu thật khác nội suy patch, song chưa vượt ngưỡng. Câu hỏi là những hướng do conv1 khuếch đại mạnh trong ảnh màu có làm chìm chi tiết của sketch ngay tại không gian token không. Gọi W trọng số conv1 đã trải phẳng, G = W W^T, mu = tr(G)/768. Thay đầu ra patch z bằng (G/mu + I)^(-1/2) z rồi bảo toàn chuẩn riêng mỗi token trước khi cộng đúng mã vị trí và giữ nguyên mọi lớp sau. Đây là whitening có điều chuẩn theo tỉ lệ năng lượng trung bình của encoder. Không ước lượng từ ảnh, không thay pixel, màu, nét hay số token. Một phép can thiệp ở phía sketch. So với giữ phổ nhưng tráo trục, đổi dấu số mũ, xóa thay đổi chuẩn riêng, chỉ dùng độ lớn. Nếu chỉ có hiệu ứng độ lớn hoặc tráo cũng tốt, hoặc gain dưới 1,5 hay CI lớp không dương cả hai thì bỏ. Đo thêm khớp tên top10 trong evaluator đối chiếu P281. Đây là giả thuyết, không nhận whitening là phát minh. Chưa đủ điều kiện đưa lên toàn tập.

## Thăm dò trên toàn gallery, 40 sketch mỗi lớp

|Split|Phép đọc|mAP|Δ Route|CI 95% cụm lớp|P|Ảnh đúng vào / ra top 200 mỗi truy vấn|
|---|---|---:|---:|---|---:|---|
|1|CLIP|30.605|-46.028|-51.417 tới -40.719|41.79|0.00 / 0.00|
|1|Route|76.633|+0.000|0.000 tới 0.000|81.91|0.00 / 0.00|
|1|polar|67.286|-9.348|-12.043 tới -6.804|72.74|19.19 / 37.75|
|1|shuffle|73.361|-3.272|-4.799 tới -1.733|78.85|17.98 / 23.90|
|1|reverse|71.886|-4.747|-6.108 tới -3.406|76.70|18.15 / 28.23|
|1|nonorm|71.138|-5.495|-8.155 tới -3.045|75.80|16.25 / 28.34|
|1|scale|76.317|-0.316|-1.261 tới 0.572|81.39|10.63 / 11.80|
|2|CLIP|34.949|-37.993|-45.968 tới -29.284|32.74|0.00 / 0.00|
|2|Route|72.941|+0.000|0.000 tới 0.000|71.57|0.00 / 0.00|
|2|polar|63.911|-9.030|-13.431 tới -4.765|62.34|19.99 / 38.47|
|2|shuffle|69.764|-3.178|-6.171 tới -0.259|68.49|19.04 / 25.22|
|2|reverse|68.359|-4.582|-7.213 tới -2.253|67.08|18.71 / 27.70|
|2|nonorm|65.951|-6.990|-11.999 tới -2.555|64.67|17.07 / 30.88|
|2|scale|73.309|+0.367|-1.561 tới 2.388|71.73|13.31 / 13.00|

Loại theo ngưỡng đã ghi. Không chọn lại một đối chứng làm ứng viên.
Xem [bảng số](scores.csv) và [thời gian](runtime.csv). Dùng AP@all và P@100 cho Ext-1, AP@200 và P@200 cho Ext-2. Không dùng TU-Berlin.
