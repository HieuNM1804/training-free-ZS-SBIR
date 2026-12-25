# P150 · Sketch và photo ở attention 11

**Không đủ bằng chứng cho H1 và H2.** Khi chỉ thay phía photo thay vì chỉ thay phía sketch, mAP thấp hơn 2,868 điểm, CI95 của BA−AB là [−4,881, −0,875]. Hiệu này còn −2,656 điểm khi 2.500 nguồn có cùng trọng số. Biên cosine của nguồn cũng giảm nhưng CI95 của chênh lệch AUC trong lớp vẫn chứa 0. Không quy lỗi phân biệt ảnh nguồn chủ yếu cho photo. A là sau attention 11, B là ngay trước đó. Ký tự đầu chỉ sketch. Cùng đầu đọc FP. Khoảng 95% ghép 25 lớp trên 14.179 sketch, 10.000 lượt, seed 42. [Kế hoạch](plan.md) · [Bảng chi tiết](decision.json).

|Đại lượng|AB−BB|BA−BB|AA−AB−BA+BB|BA−AB|
|---|---|---|---|---|
|I|-0.0063 [-0.0084, -0.0042]|-0.0096 [-0.0121, -0.0072]|0.0056 [0.0042, 0.0072]|-0.0033 [-0.0061, -0.0006]|
|C|-0.0360 [-0.0425, -0.0290]|-0.0596 [-0.0691, -0.0498]|0.0331 [0.0261, 0.0399]|-0.0237 [-0.0314, -0.0158]|
|G|-0.0423 [-0.0494, -0.0346]|-0.0692 [-0.0791, -0.0590]|0.0387 [0.0318, 0.0456]|-0.0269 [-0.0350, -0.0185]|
|source_auc|-0.6234 [-1.1521, -0.0672]|-1.7174 [-2.5177, -0.9612]|0.2274 [-0.1593, 0.6146]|-1.0940 [-2.2519, 0.0133]|
|other_AP|-1.0986 [-2.2825, 0.1288]|-3.9618 [-5.2550, -2.6493]|0.1021 [-1.1765, 1.2434]|-2.8632 [-4.8724, -0.8735]|
|AP|-1.0999 [-2.2855, 0.1297]|-3.9681 [-5.2639, -2.6533]|0.1019 [-1.1788, 1.2450]|-2.8682 [-4.8812, -0.8747]|

I, C và G theo [P149](../P149/README.md). Đơn vị là cosine cho biên và điểm phần trăm cho AUC, AP.

Lỗi CLIP nghiêm ngặt, B đúng và A sai chiếm 3.5200 [2.7333, 4.4709] điểm AP mất ban đầu theo lấy mẫu. AB sửa 72.1602 [66.6086, 76.9817]%, BA sửa 47.0476 [39.6346, 53.2866]%. Hiệu -25.1126 [-34.8350, -16.7753] điểm phần trăm. Khi yêu cầu FP cũng sai nghiêm ngặt, các biên lưu được chỉ xác định hiệu trong [-77.789, 36.156]. Đây là cận giao theo từng truy vấn, không phải CI.

Mọi lỗi CLIP nghiêm ngặt chiếm 69.8392 [63.2432, 76.2626] điểm AP mất ban đầu theo lấy mẫu. AB sửa 85.2991 [82.6905, 87.8248]%, BA sửa 83.7041 [81.0041, 86.2277]%. Hiệu -1.5951 [-2.8064, -0.4055] điểm phần trăm. Khi yêu cầu FP cũng sai nghiêm ngặt, các biên lưu được chỉ xác định hiệu trong [-74.678, 70.112]. Đây là cận giao theo từng truy vấn, không phải CI.

Chạy check.py trên 142 phần P147, đối chiếu với P144. Không suy hiệu ứng theo vị trí hay nền. Chỉ dùng để chẩn đoán trên Ext‑1.
