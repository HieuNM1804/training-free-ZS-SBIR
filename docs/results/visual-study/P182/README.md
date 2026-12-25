# P182 · Loại phép trừ phản ứng trung bình của các patch nhận

Ở lỗi CLIP và FP cùng sai, trừ phần phản ứng chung của MLP 11 sửa tốt hơn tráo cột 1,54 điểm phần trăm nhưng kém tắt attention cả hai phía 4,14 điểm. Ba giả thuyết và cả sáu tiêu chí đều trượt. Mức chênh giữa can thiệp sketch và photo có sẵn trước khi trừ. Hai can thiệp thường đồng ý trên cùng bản vẽ. Kiểm tra giới hạn của việc thay đường cộng theo truy vấn cho thấy cả bảy cặp đối chứng đều không đủ mức tăng.

|Can thiệp|mAP toàn bảng|mAP@200|
|---|---:|---:|
|CLIP gốc|30,161|42,341|
|FP|69,159|77,421|
|Psham|70,353|78,495|
|Tắt attention|69,147|77,396|
|Giữ MLP|69,343|77,733|
|Tráo cột|68,035|76,731|
|Trừ trung bình chung|68,246|76,839|
|Chỉ sketch|67,667|76,141|
|Chỉ photo|70,039|78,486|
|Cả hai|67,797|76,412|

So với Psham, chênh −2,556 [−4,006, −1,178], giảm ở 19/25 lớp. Sửa 1.360.758.570 cặp và làm hỏng 2.781.377.608. Có 302.485 ảnh đúng vào và 369.733 ra top 200. Dải hạng sau 1.000 đóng góp −1,984. So với FP, chênh −1,362 [−2,769, +0,0004]. So CLIP gốc, chênh +37,636 [32,540, 42,853].

Ext‑1 phát triển, 14.179 sketch RGB riêng lẻ, 17.100 photo giữ trùng. Hai T4 offline. 142 đoạn khớp hai kho đầy đủ. Đảo gallery làm đổi hai vị trí trong top 200 của Off ở hai lượt, giữ thành viên. Chưa đạt kiểm tra tuyệt đối. Dựng index 194–197 giây, đỉnh 1,94 GB. Trung vị 33,6–34,1 ms cho 13 hàng đo chung. [Khóa](plan.md) · [Nguồn](sources.md) · [Cặp](paired.json) · [Hậu kiểm](interaction.json) · [Kết luận](decision.json) · [Kiểm tra](validation.json)

## Giới hạn của thay đường cộng theo bản vẽ

[Ghi nhận sau chấm](interaction.json). P182 chỉ sửa photo hơn chỉ sửa sketch 2,372 [1,275, 3,526]. Ở P115 chỉ cắt đường cộng trực tiếp, giữ MLP, chênh đã là 2,008. Hiệu hai chênh lệch 0,364 [−0,422, 1,217]. [Tỷ lệ trùng](effects.json) về phía có AP cao hơn là 84,32%. Tách theo nguồn ở 14.178 truy vấn có bản vẽ khác, tỷ lệ này còn 66,95% khi ghép khác bản vẽ cùng nguồn, 64,45% khi ghép khác nguồn cùng lớp. [Đối chiếu nguồn](source.json) chỉ là phân tích, không dùng bản vẽ thứ hai để suy luận.

[Cận trên](result.json) bằng trung bình max AP từng sketch trong từng cặp đã đo. Nếu chọn giữ hay bỏ đường cộng trực tiếp ở sketch trong khi cố định bỏ ở photo, cận là 71,334. Lớn nhất trong bảy cặp là 71,346 so với ngưỡng 72,353. Không dùng nhãn để truy hồi. Cận này không áp dụng cho thay đổi bên trong từng head hay cách biểu diễn khác. Dừng lựa chọn nhị phân giữa từng cặp này. Bước tới đo tổn thất chung khi thay đổi cả họ biểu diễn.

Lệnh tái kiểm từ workspace trên kho thực nghiệm gồm smoke.py, finish.py, sides.py, overlap.py, source_match.py và ceiling.py trong experiments/visual_recipient_effect. Trước khi tổng hợp cần P115 và 142 đoạn P182 trong vùng evaluator. Các đối chứng cùng ID khớp AP, AP@200, P@100 và số đúng top 200.
