# P1002 · Kiểm tra mọi cặp đóng góp vào AP

**Loại thay riêng F49 bằng đầu ra photo gốc.** Trên 1.000 / 840 sketch, xét mọi ảnh đúng trong cutoff của cách xếp sai và mọi ảnh sai đứng trước. Mỗi cặp có trọng số 1/(rH), r là hạng ảnh đúng, H là số ảnh đúng trong cutoff. Chỉ tính bất đồng khi hai cách so sánh đều có biên khác 0. Ghi riêng số trường hợp hòa và không có hit. Đây là tỷ lệ có trọng số trong từng nhóm, không phải thay đổi mAP.

|Đọc qua cùng 32.875 từ|Giữ đúng khi P376 đúng, cosine N49/F49 sai|Sửa khi P376 sai, cosine đúng|
|---|---:|---:|
|Chỉ photo gốc|92,83 / 92,72%|35,64 / 35,28%|
|Chỉ sketch gốc|94,11 / 93,25%|26,51 / 33,01%|
|Cả hai gốc|89,24 / 89,69%|39,99 / 41,86%|

Thay riêng photo không qua ngưỡng 55% ở phía sửa. Khoảng tin cậy 95% của tỷ lệ sửa là [31,43, 39,47] / [27,26, 43,69]. P1001 đo trực tiếp mức thay đổi −0,79 / −1,84 mAP trên cùng mẫu. Không trộn điểm. Hai T4 mất 76,38 / 29,38 giây từ cache. Kiểm tra đếm trực tiếp ở truy vấn đầu và cuối. Tái lập P1001 sai số dưới 5,1e−16. Bootstrap ghép lớp 10.000 lượt seed 42. [Thiết kế](plan.md) · [Bảng](effects1002.csv) · [Mã](p1002.py) · [Hậu kiểm](report1002.py).
