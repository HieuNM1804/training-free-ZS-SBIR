# Tín hiệu phân biệt các từ xếp sát nhau

Trên từng sketch, xét các cặp hạng 11–12, 13–14, …, 31–32 của Route. Giữ cặp khi biến thể đưa từ hạng thấp hơn vào top 10 và từ hạng cao hơn ở ngoài. Đo AP khi dùng riêng mỗi từ truy hồi cùng photo. Lấy trung bình chênh trong một sketch rồi trung bình trên các sketch có ít nhất một cặp. Khoảng tin cậy 95% bootstrap theo lớp trên nhóm đó. Chỉ là phân tích sau chấm, không dùng làm benchmark.

|Đối chứng|Split|Số sketch|Số cặp|Δ AP|CI 95%|
|---|---|---:|---:|---:|---|
|P258|1|664|1026|-2.14|-6.28 đến +1.52|
|P272|1|534|749|+1.14|-2.69 đến +5.07|
|P281|1|257|315|+1.06|-6.17 đến +7.46|
|P282|1|585|865|-3.23|-7.09 đến +0.45|
|P283|1|421|562|-8.27|-12.29 đến -4.47|
|P258|2|583|940|+0.31|-3.62 đến +4.40|
|P272|2|456|675|+1.76|-2.53 đến +5.70|
|P281|2|198|249|-1.36|-10.46 đến +7.68|
|P282|2|496|763|-2.39|-6.13 đến +1.65|
|P283|2|374|497|-10.53|-16.25 đến -5.09|

Đọc từ block 10 (P258) không cho lợi thế ổn định. Ngữ cảnh các từ còn lại (P283) ưu tiên các từ có AP thấp hơn trong phép so này. Các nhóm được chọn khác nhau giữa các phép thử. Không suy rộng kết quả thành mệnh đề mọi tầng đều thiếu thông tin.
