# P214 · Lợi ích trên sketch khó đảo chiều khi ghép theo AP ban đầu

So với Best202, ProfileP chỉ thay dãy trọng số token ở photo và giữ nguyên thứ tự. Trên Ext-1, phần tăng trung bình là 2,110 điểm và phần giảm là −1,108 khi chia cả hai tổng cho 14.179 truy vấn. Mức ròng +1,002 đi cùng 5.126 truy vấn tăng AP. Mọi phân nhóm dưới đây chỉ để phân tích sau chấm.

## Hai kiểm định theo trung vị

Dùng AP CLIP gốc thấp hơn trung vị làm nhóm khó. Trong cùng lớp, nhóm khó tăng 2,353, nhóm dễ giảm 0,462. Hiệu 2,815 [2,010, 3,694], dương 23/25 lớp. Khi lấy trung vị riêng từng ảnh nguồn, hai mức tăng là 1,961 và 0,029. Hiệu 1,932 [1,366, 2,556], dương 24/25 lớp. Có 7 và 1.403 truy vấn bằng trung vị, vẫn giữ trong số liệu toàn tập. [Kế hoạch](plan.md) và [kết quả](decision.json).

## Cùng ảnh nguồn và cùng khoảng điểm ban đầu

So sánh từng cặp theo chiều AP thị giác thấp trừ cao. Mỗi nguồn có trọng số bằng nhau trong lớp, lấy trung bình 25 lớp. Cột cuối là chênh lệch mức tăng AP khi thay ProfileP cho Best202. CI95 dùng bootstrap ghép lớp 10.000 lần, seed 42.

|Chia theo|Cặp|Nguồn|Chênh lệch tăng AP [CI95]|Lớp dương|
|---|---:|---:|---|---:|
|CLIP_all|35852|2499|1.427 [1.000, 1.894]|24|
|CLIP_matched|12661|2078|-0.456 [-0.746, -0.229]|4|
|FP_all|35852|2499|1.571 [1.148, 2.033]|24|
|FP_matched|12661|2078|-0.548 [-0.792, -0.362]|0|

`matched` giữ các cặp có AP Best202 lệch tối đa một điểm. [Dự đoán bổ sung](matched.md) trượt cả hai phép thử. Tập cặp thay đổi khi ghép. Chưa thể kết luận quan hệ nhân quả hoặc dùng độ khó để điều khiển truy hồi. Phân nhóm sau khi xem P208, một tập phát triển. Xem [dữ liệu gộp](matched.json).
