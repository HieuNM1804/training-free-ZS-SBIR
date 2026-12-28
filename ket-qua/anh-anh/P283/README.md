# P283. Mỗi giả thuyết phải được các từ khác cung cấp ngữ cảnh

P279 và P280 cho thấy từ xếp thấp của sketch có ích. Ở P281 mô tả độc lập của một từ từ CLIP text không lý giải được phân bố từ sketch. P273 giới hạn 32 từ rồi bắt hai từ là tên khác của cùng vật. Ở đây dùng thông tin của từng sketch, ngữ cảnh không cần đồng nghĩa, không sửa điểm photo. Một nguồn 32875 token, RGB gốc, không gradient, không tối ưu token. Không dùng nhãn khi truy hồi.

Trên 256 từ đầu (độ sâu thứ hai P279), lấy phân bố q từ Route. Với từ i, token chỉ ngữ cảnh c_i bằng trung bình embedding đầu vào các từ còn lại với trọng số q chuẩn hóa lại sau khi bỏ i. Thay mạo từ thứ hai trong câu drawing bằng c_i. Tính lại xác suất các từ bằng CLIP text gốc trên 256 câu đó, cùng beta 90. Thay vector sketch cũ bằng phân bố mới, giữ photo. Khi đã có ngữ cảnh mà nhiều vật cùng phù hợp, cơ chế có thể làm tăng thiên kiến xác nhận. Đối chứng cùng hỗ trợ 256, cùng token ngữ cảnh khi cho phép tự dùng từ, đảo liên kết giữa từ và token, và token trung bình toàn bộ từ điển. Bỏ nếu không tăng 1,5 điểm trung bình và CI lớp dương từng split, hoặc không vượt việc cho phép tự dùng từ. Đo lỗi mới ở truy vấn dễ. Tách chi phí thêm encoder text trên từng query. Prompt điều kiện và token mềm đã có tiền lệ, chưa tuyên bố mới.

## Thăm dò trên toàn gallery, 40 sketch mỗi lớp

|Split|Phép đọc|mAP|Δ Route|CI 95% cụm lớp|P|Ảnh đúng vào / ra top 200 mỗi truy vấn|
|---|---|---:|---:|---|---:|---|
|1|CLIP|30.605|-46.028|-51.417 tới -40.719|41.79|0.00 / 0.00|
|1|Route|76.633|+0.000|0.000 tới 0.000|81.92|0.00 / 0.00|
|1|exclude|70.068|-6.565|-8.461 tới -4.760|78.04|24.39 / 32.58|
|1|support|76.504|-0.129|-0.591 tới 0.377|81.62|1.41 / 1.98|
|1|include|68.803|-7.831|-10.059 tới -5.716|76.04|26.15 / 37.78|
|1|shuffle|68.738|-7.895|-10.168 tới -5.748|75.97|26.17 / 37.94|
|1|neutral|76.236|-0.397|-2.026 tới 0.871|80.82|23.97 / 26.05|
|2|CLIP|34.949|-37.993|-45.968 tới -29.284|32.74|0.00 / 0.00|
|2|Route|72.941|+0.000|0.000 tới 0.000|71.57|0.00 / 0.00|
|2|exclude|63.830|-9.112|-13.412 tới -4.755|62.66|20.14 / 37.96|
|2|support|72.694|-0.247|-0.480 tới -0.037|71.28|2.17 / 2.75|
|2|include|62.197|-10.745|-16.159 tới -5.633|61.28|21.20 / 41.79|
|2|shuffle|62.285|-10.656|-16.034 tới -5.559|61.34|21.21 / 41.68|
|2|neutral|70.275|-2.666|-6.323 tới 0.486|68.95|19.38 / 24.62|

Loại theo ngưỡng đã ghi. Không chọn lại một đối chứng làm ứng viên.
Xem [bảng số](scores.csv) và [thời gian](runtime.csv). Dùng AP@all và P@100 cho Ext-1, AP@200 và P@200 cho Ext-2. Không dùng TU-Berlin.
