# Tách đổi hệ trục, trọng số theo hướng và độ dài photo

18/12/2026 · `research/cls-recipient-contrast` · `4922e206` · T4 · chỉ Ext‑1. [Kế hoạch](role_donorpolar-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_donorpolar.py) · [CPU](../../../experiments/ext1_pair_replay/role_donorpolar_report.py) · [Dữ liệu](role_donorpolar.npz) · [Bảng](role_donorpolar.txt) · [Hoán đổi MLP](role_paireddonor.md).

Cố định toàn bộ truy vấn, gallery và ba lần rút ID 43–45. Hiệu đo bằng mAP với donor sketch trừ donor photo cùng ID, lấy donor khác ảnh nguồn nhưng cùng lớp truy vấn. M là hiệp phương sai chéo của text theo μ, bằng Hs Q hoặc Q Hp, Q trực giao. Dùng 5.000 bootstrap lớp seed 42. Mốc I trùng. M so với tính trực tiếp chênh tối đa 0,0028 mAP mỗi điều kiện.

| Phép đọc | Hiệu donor [CI95] | mAP không đổi donor |
|---|---:|---:|
| I |−11,453 [−13,958, −9,239]|29,823|
| Q |−12,444 [−15,395, −9,886]|32,969|
| Hs |+5,971 [2,850, 9,243]|41,543|
| Hp |+1,806 [−0,722, 4,442]|35,410|
| M |+4,707 [2,002, 7,632]|41,473|
| Cosine sau ánh xạ cân bằng căn trị kỳ dị |−0,151 [−3,529, 3,506]|53,563|

Đổi trọng số theo trục có tác dụng lớn hơn phép quay ở 25/25 lớp theo cả hai cách phân rã. Tuy nhiên Hp có CI chứa 0 nên không đạt tiêu chí quy riêng cho phép đổi trọng số. Chuẩn hóa độ dài làm hiệu đổi −4,857 [−6,208, −3,576]. Trên từng truy vấn, chuẩn sketch chỉ nhân hằng số dương nên thay đổi thứ tự do chuẩn photo, trừ sai số làm tròn. Mất ý nghĩa thống kê không chứng minh bất biến. Khoảng hiệu thắng ảnh nguồn khi bỏ donor khỏi phép đếm vẫn dương. Không so mAP trên 2.500 truy vấn chẩn đoán với điểm phương pháp toàn tập.
