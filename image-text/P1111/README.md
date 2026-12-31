# P1111 | Kiểm tra cả phần ảnh mở rộng

Giữ đối thủ P1110. Trên 14.600 / 10.452 ảnh ngoài danh sách nguồn, tỷ lệ chọn đúng giữa hai tên là 99,11% / 96,99%. Hơn sketch 35,61 [26,32, 45,30] / 25,30 [16,89, 33,65] điểm phần trăm. Cần kiểm soát cách chọn đối thủ trước khi diễn giải nguyên nhân.

Hậu kiểm có nhãn trên Sketchy, không phải mAP. Hai nửa gallery P302 đổi vai, chia đều khi hòa. Bootstrap theo lớp 10.000 lượt seed 42. Tái lập collect.py qua research.ipynb với cache P1066 và P301, rồi audit.py --v114 <V114/full1> theo P1094. Xem plan.md và summary.csv.
