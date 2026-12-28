# P500 · Độ dài của vector text và thứ tự từ

Hậu kiểm P499, 1.000 / 840 sketch, đủ gallery DD. Thay độ dài từng vector bằng độ dài trung bình sau phép chiếu tương đương nhân logit DD của mỗi từ với tỉ lệ chuẩn r. Đặt μ là trung bình của logit L trên 32.875 từ. Hiệu logit bằng μ(r−1) + (L−μ)(r−1). Chỉ số hạng đầu mang mức tương đồng chung vào quyết định giữa các từ. Đối chứng thứ hai tách thay thứ tự từ và thay dãy xác suất đã sắp. Phân bổ Shapley hai yếu tố cho từng cặp riêng. Không cộng chéo hai phân rã. CI ghép cặp theo lớp 10.000 lượt seed 42.

|Yếu tố|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|mean|-12.610 [-16.385, -9.027], 79.8%|-12.954 [-17.401, -8.274], 81.4%|
|content|-3.194 [-4.224, -2.242], 20.2%|-2.951 [-4.641, -1.050], 18.6%|
|order|-16.273 [-20.959, -11.792], 103.0%|-18.446 [-24.693, -11.750], 116.0%|
|spectrum|+0.470 [-0.198, +1.160], -3.0%|+2.542 [+1.252, +3.973], -16.0%|

Hai đầu mút khớp P499 đến từng AP. Đây là hậu quả của can thiệp phá chuẩn, chưa phải nguyên nhân lỗi của DD. Tái lập với cache P308, P350, P351 bằng run.py launch, run.py check, report.py và effect.py.