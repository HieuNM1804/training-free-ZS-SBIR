# P1003 · Phần mất AP khi cả bảy cách đọc đều xếp sai

Tại mỗi ảnh đúng ở hạng r, tính 1/(rH) cho mỗi ảnh sai đứng trước mà cả bảy cách đọc đều cho điểm cao hơn ảnh đúng. H là số ảnh đúng trong cutoff của P376. Ghi riêng các trường hợp hòa của P376 và các lượt H=0. Mỗi truy vấn có trọng số bằng nhau.

|Điểm AP mất theo P376|Ext‑1, 1.000 sketch|Ext‑2, 840 sketch|
|---|---:|---:|
|Tổng|23,762|25,190|
|P376 và cosine N49/F49 cùng xếp sai|15,254|10,270|
|Cả bảy cùng sai|7,486 [5,759, 9,332]|3,162 [2,035, 4,420]|
|Không có hit|0|4,643|

Hai hàng cùng sai lồng nhau. Cả bảy cùng sai chiếm 31,51% / 12,55% tổng phần mất. Bảy cách đọc gồm hai cosine, P376, DD và ba cách thay đầu đọc gốc qua từ P1001. Không đạt ngưỡng ưu tiên 4 ở cả hai tập. Riêng Ext‑2 có 39 truy vấn không hit. Không suy ra số điểm có thể thu hồi hay trần của một bộ chọn.

Chẩn đoán trên tập phát triển. Bootstrap lớp ghép 10.000 lần seed 42. P1003 xác nhận bảy cột AP với P1001 và P968, sai số tối đa 1,50e−7. T4 50,82 / 24,41 giây từ cache. Chạy p1003 sau P1001 và P968, rồi report1003.py sau P1002. [Thiết kế](plan.md) · [Bảng](effects1003.csv).
