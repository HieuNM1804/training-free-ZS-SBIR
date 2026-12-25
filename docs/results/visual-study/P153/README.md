# P153 · Còn bao nhiêu lỗi sau khi MLP 11 đã sửa?

**Nhóm đảo ở attention 11 chỉ chiếm 8,258% phần tổn thất CLIP nghiêm ngặt vẫn sai ở Psham.** Phân tích hậu nghiệm từ P147. Thu hẹp phạm vi nghiên cứu vào đó sẽ bỏ sót phần lớn cặp cần sửa. Cần đo tiếp trên chính các lỗi còn lại ở đầu đọc cuối và các lỗi mới do nó gây ra.

Gọi E gồm cặp CLIP xếp sai, B10 đúng, A11 sai, tất cả nghiêm ngặt. B10 và A11 là phép dò FP trên patch, không phải CLS gốc. Dùng hạng r của dương trong bảng CLIP, R dương, trọng số mỗi cặp 1/(Rr). E chiếm 3,520 điểm theo trọng số này. MLP 11 đưa 67,393% trong đó trở về đúng. Tách hòa, chỉ xét sai nghiêm ngặt ở cả hai đầu khi tính phần còn lại.

|Đầu đọc|Sửa trong E (%)|Còn sai trong E|Còn sai ngoài E|Tỷ trọng E (%)|Tỷ trọng E, đều theo nguồn (%)|
|---|---|---|---|---|---|
|FP|67.393 [62.414, 72.019]|1.148 [0.857, 1.474]|8.863 [7.126, 10.723]|11.466 [9.531, 13.719]|11.395 [9.556, 13.612]|
|Qproj|71.628 [66.758, 76.275]|0.999 [0.762, 1.262]|8.527 [6.819, 10.349]|10.484 [8.862, 12.423]|10.429 [8.891, 12.299]|
|P01|78.304 [74.241, 82.101]|0.764 [0.562, 0.991]|8.789 [7.023, 10.671]|7.995 [6.505, 9.704]|7.944 [6.533, 9.614]|
|Psham|78.048 [74.171, 81.683]|0.773 [0.560, 1.015]|8.585 [6.893, 10.424]|8.258 [6.612, 10.192]|8.202 [6.637, 10.114]|
|B00|77.917 [73.456, 82.345]|0.777 [0.527, 1.077]|8.919 [7.161, 10.900]|8.017 [6.081, 10.198]|7.903 [6.046, 10.068]|

Đây là khối lượng cặp theo hạng ban đầu, không phải cận thay đổi mAP. Không bao gồm lỗi mới CLIP vốn xếp đúng. Xấp xỉ lấy tối đa 16 âm phân tầng mỗi dương, CI95 bootstrap ghép 25 lớp, 10.000 lượt seed 42, chưa phản ánh bất định do lấy mẫu âm. Ext‑1 đủ 14.179 sketch, 2.500 nguồn, 17.100 photo. Dùng check.py tại thư mục chứa ket-qua và 142 phần P147. [Thiết kế](plan.md) · [Chi tiết](decision.json) · [Chấm gốc](../P147/README.md).
