# P512 · Khoảng cách tới các mặt phân cách từ

Với sketch x, mỗi từ i nhận logit −90 nhân khoảng cách lớn nhất tới một nửa không gian bị vi phạm x⋅(tᵢ−tⱼ) ≥ 0. Đây là chặn dưới khoảng cách tới vùng đứng đầu, có thể lỏng khi nhiều ràng buộc cùng hoạt động. So với P365 và P394, xét mọi đối thủ. Không nhận novelty cho khoảng cách tới siêu phẳng. Thử trên 40 sketch mỗi lớp, toàn gallery DD, bootstrap cụm lớp ghép cặp 10.000 lượt seed 42.

|Cấu hình|Ext-1|Ext-2|
|---|---:|---:|
|DD|76.4229|74.5081|
|boundary|76.0973|72.5001|
|winner|76.1424|72.5974|
|order|76.6308|74.4760|
|spectrum|75.5412|72.0384|

Chênh DD và hai giới hạn CI lần lượt -0.3257 / -1.0954 / 0.5953 và -2.008 / -2.934 / -0.9918. Xem scores.csv và checks.json. Chạy run.py launch, run.py check và report.py sau P308, P350, P351.

Loại vì không đạt +1,5 đồng thời.
