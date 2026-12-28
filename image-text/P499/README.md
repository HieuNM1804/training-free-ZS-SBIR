# P499 · Bias LayerNorm cuối của text

Cố định toàn bộ nhánh photo. Tại sketch, từ w có vector trước L2 là Y_w, bias chiếu là b. Bỏ hạng xᵀb/‖Y_w‖. Rời rạc theo từ vì mỗi mẫu số khác nhau. Mẫu 1.000 / 840 sketch và toàn gallery. Bootstrap ghép cặp theo lớp 10.000 lượt seed 42.

|Cấu hình|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76.4229|74.5081|
|intercept|75.7787|74.2643|
|no-bias|76.1043|74.4795|
|raw|60.6194|58.6039|
|reverse|76.8732|74.2390|
|perm|76.3539|74.3671|
|order|75.9176|74.0285|

So với DD [trung bình / dưới / trên] -0.6442 / -1.1601 / -0.2001 và -0.2438 / -1.3047 / 1.0343. Sai số tái tạo text dưới 3e−7. Xem scores.csv và checks.json. Tái lập với cache DD P308, P350, P351. Chạy run.py launch, run.py check và report.py.

Loại vì không đạt +1,5 đồng thời.
