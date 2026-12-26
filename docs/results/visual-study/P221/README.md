# P221 · Cùng đảo hạng chưa chắc cùng cơ chế

Đối chứng hồi cứu Ext-1, không thay encoder. Dùng 14.179 sketch, 17.100 photo kể cả trùng. Trong mỗi hàng chỉ tắt β cuối phía sketch khi giữ β photo. Toàn bảng lấy chênh giữa trung bình cosine của ảnh đúng và ảnh sai, mỗi sketch có trọng số như nhau. Nhóm khó gồm bộ ba CLIP và FP cùng xếp sai nghiêm ngặt. Dùng mẫu phân tầng của evaluator P205, P207 với trọng số mất AP của CLIP gốc. Thắng nghiêm ngặt tính sau ánh xạ KD. CI95 bootstrap ghép lớp 10.000 lượt seed 42.

| Cách đọc ảnh | Δ mAP | Δ biên toàn bảng | Δ biên nhóm khó [CI95] | Δ tỷ lệ thắng nhóm khó, điểm % [CI95] |
|---|---:|---:|---:|---:|
| CLIP gốc |+8,759|+0,01406|+0,00819 [0,00216 đến 0,01471]|+14,40 [12,00 đến 17,12]|
| CLS qua từ |+5,939|−0,03977|+0,00307 [−0,00859 đến 0,01664]|−4,78 [−10,06 đến 1,17]|
| FP qua từ |+7,997|−0,02254|+0,00828 [−0,01969 đến 0,03382]|+2,02 [−1,50 đến 5,54]|
| FP sketch, Route photo qua từ |+5,484|−0,01502|+0,01788 [0,00825 đến 0,02815]|+3,73 [0,89 đến 6,81]|

Với mᵢⱼ là biên đúng trừ sai khi trạng thái β là i ở sketch và j ở photo, D = m₁₁ − m₀₁ − m₁₀ + m₀₀. D đo thay đổi tương phản giữa hai photo chiếu lên hướng đổi của sketch. Cặp chỉ sai khi cùng bật cả hai vẫn có thể có D dương. Ví dụ các trạng thái 00, 10, 01, 11 lần lượt có biên 0,30, 0,05, 0,05, −0,10 thì D bằng 0,10.

H1 và H2 đều trượt ở FP qua từ. D dương rõ trên toàn bảng 0,07567 [0,04908 đến 0,10426]. Trên nhóm khó D là 0,00630 [−0,01692 đến 0,03073]. Cả biên và tỷ lệ thắng trong nhóm này chưa tăng chắc chắn. H2 đạt ở CLIP gốc và ở FP sketch với Route photo. So sánh thăm dò. Trong CLIP gốc, cả 25 lớp có tỷ lệ thắng tốt hơn. Nhóm khó chọn theo lỗi của CLIP gốc nên mức tăng ấy được đo so với tỷ lệ thắng ban đầu bằng 0. Không gán kết quả này cho riêng các cặp 1110 của P220.

[Kế hoạch](plan.md) · [Kết quả](decision.json) · [Mức tăng AP và giới hạn](../P220/README.md). Chạy check.py từ thư mục chứa ket-qua với các tệp đã kiểm tra của P205 và P207. Các kiểm tra bao gồm checksum, đối chiếu ID, lớp và hai hàng cùng CLIP, FP, cộng lại khối lượng mất AP và đối chiếu hai phần theo hạng. Không dùng probe làm cơ chế truy hồi.
