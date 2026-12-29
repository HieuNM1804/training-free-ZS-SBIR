# Báo cáo tiến độ trên hai split Sketchy, 27/12/2026

Điểm toàn tập đã kiểm tra ở [tổng hợp](tien-do-80.md). Trong vòng này, khi ưu tiên split có mAP thấp hơn, P249 dùng prompt drawing chung đạt 76,251 và 74,527. Mục tiêu >80 ở từng split vẫn chưa đạt. Cả hai là tập phát triển.

## Thử nghiệm 40 sketch mỗi lớp, toàn gallery

| Thử nghiệm | Split | Số sketch | mAP | Chênh Route | CI 95% theo lớp |
|---|---|---:|---:|---:|---|
|P281|Ext-1|1000|42.338|-34.295|-40.427 đến -28.215|
|P281|Ext-2|840|54.107|-18.835|-26.817 đến -10.472|
|P282|Ext-1|1000|67.286|-9.348|-12.043 đến -6.804|
|P282|Ext-2|840|63.911|-9.030|-13.431 đến -4.765|
|P283|Ext-1|1000|70.068|-6.565|-8.461 đến -4.760|
|P283|Ext-2|840|63.830|-9.112|-13.412 đến -4.755|
|P284|Ext-1|1000|76.647|+0.014|-0.556 đến +0.545|
|P284|Ext-2|840|72.507|-0.434|-1.883 đến +0.937|

Chỉ liệt kê kết quả đã thu đủ. P281 kiểm tra KL, P282 cân bằng hướng chiếu patch, P283 ngữ cảnh loại chính từ, P284 đồng nhất hai hình thái. [Chẩn đoán có nhãn](P279/README.md) và [cắt từ](P280/README.md) tách riêng. Chưa xác nhận đóng góp mới.

## Bằng chứng chẩn đoán

P280 cho thấy khôi phục các từ ngoài top 32 phía sketch giúp +2,387 và +3,042 điểm so với phiên bản cắt từ. Đây là hiệu ứng bỏ thành phần của Route gốc. P274 dùng nhãn nửa gallery để chọn trong 32 từ rồi đo trên nửa còn lại. Chênh lệch +8,777 và +14,944 so với Route trên cùng nửa chỉ cho thấy dư địa của bộ chọn có nhãn. Chưa có cách chọn không nhãn đạt mức cải thiện này. Xem [kiểm tra chuyển giao](P274/validation.csv) và [hiệu ứng cắt từ](P280/interaction.csv).

## So với đối chứng toàn tập

P241 qua từ điển CLIP gốc đạt 74,313 và 72,871. P249 dùng fixed-prefix trên 49 patch và câu drawing chung đạt 76,251 và 74,527. Chênh +1,939 và +1,656 bao gồm cả hai thay đổi. Khi chỉ đổi câu trên Route, chênh còn −0,218 và +1,069. Không có bằng chứng cải thiện đồng nhất từ riêng prompt. Cần thêm hơn 3,749 và 5,473 điểm để vượt ngưỡng. Xem [đối chứng](P249/scores.csv).

## Đối chiếu từng truy vấn trên toàn tập

So P249 DD với CLIP qua cùng 32.875 từ của P241. Hai thay đổi là Route và prompt chung. Khoảng 95% ghép theo cụm lớp trên các tập phát triển.

- Ext-1 trên 14179 sketch, 74.313 lên 76.251, Δ +1.939 [-0.207, 3.972], tăng ở 17/25 lớp.
- Ext-2 trên 12694 sketch, 72.871 lên 74.527, Δ +1.656 [-0.826, 4.364], tăng ở 12/21 lớp.

[Đối chứng các từ đứng sát nhau và điều kiện chọn mẫu](P279/adjacent_ranks.md).
