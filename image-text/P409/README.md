# P409 · Đáp ứng vuông góc của MLP tại block 11

40 sketch mỗi lớp, 1.000 / 840 sketch, gallery đủ. CLIP ViT-B/32, một sketch RGB, photo DD, tích vô hướng, β=90. Chỉ thay patch của block 11, ngay trước lớp đọc. Với đầu vào x, attention a và MLP m, đặt d=a+m(x+a)−m(x). Giữ x+m(x), thay riêng d. CI 95% ghép cặp theo lớp, 10.000 lượt seed 42.

|Cấu hình|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Chiếu d lên a và khôi phục chuẩn|74,862|72,429|
|Chiếu lên a, không khôi phục chuẩn|75,501|72,977|
|Chỉ giữ thành phần vuông góc|76,598|74,377|
|Giữ hướng d, giảm chuẩn bằng chuẩn phần dọc|76,451|74,254|

Phép thử chính giảm −1,561 [−2,971, −0,309] / −2,079 [−3,370, −0,803]. Mất ròng 31 / 24 lượt đúng trong top 32. Không cứu tên ngoài 512. Giữ riêng thành phần vuông góc thay đổi +0,175 [−0,728, 1,040] / −0,132 [−1,319, 1,085]. Loại, không tuning. Ở block này không thể coi thành phần vuông góc là nhiễu chỉ dựa trên độ lớn P408. Phép đo không xác định nguyên nhân của chênh lệch sketch và photo.

Chạy start409.py orth409a và measure.py sau P350, P351. Xem scores.csv và vs.csv.
