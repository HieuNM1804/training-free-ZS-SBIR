# P1110 | Phân biệt cùng hai tên trên sketch và ảnh nguồn

Khi tên đúng sau hạng 32 DD, xét các cặp có cả hai tên trong từ điển. N49 đạt 63,50% / 71,69%, photo F49 đạt 99,38% / 99,14%. Có 267 trên 295 và 299 trên 312 sketch đủ điều kiện. Hạng và đối thủ chọn bằng sketch, nên có thiên lệch chọn mẫu.

Hậu kiểm có nhãn trên Sketchy, không phải mAP. Hai nửa gallery P302 đổi vai, chia đều khi hòa. Bootstrap theo lớp 10.000 lượt seed 42. Tái lập collect.py qua research.ipynb với cache P1066 và P301, rồi audit.py --v114 <V114/full1> theo P1094. Xem plan.md và summary.csv.
