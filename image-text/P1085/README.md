# P1085 | Có bao nhiêu từ hữu ích sau hạng 32?

Đo trên 136 / 92 sketch dưới 50 AP ở cả 35 cấu hình (P1063, mẫu P1066). Với mỗi từ hạng 33–512 DD, xét AP của riêng từ trên hai nửa gallery P302. Một từ đạt nếu cả hai nửa đều từ 50 trở lên. Một lớp thiếu tên trong từ điển vẫn được tính. Hậu kiểm có nhãn, tuyệt đối không dùng lựa chọn này khi suy luận. Giữ mọi bản trùng. AP@200 trên nửa Ext‑2 có mật độ khác toàn tập.

|Chỉ số sau khi bỏ tên lớp khỏi các từ đạt|Ext‑1|Ext‑2|
|---|---:|---:|
|Trung vị|5|13|
|Trung bình|9,89|22,03|
|Trung bình khi thay bằng danh sách sketch khó khác lớp|3,24|6,94|
|Chênh lệch, CI 95%|6,65 [4,38, 9,50]|15,09 [7,41, 24,94]|
|Không từ nào đạt|16,2%|0%|
|Xác suất gặp ít nhất một từ đạt trong 32 lần rút không hoàn lại|36,4%|61,0%|

Đối chứng cân bằng lớp cho từ. Bootstrap 10.000 lần seed 42 theo lớp neo, cố định nhóm cho từ. Chọn chỉ mục bằng cùng phiên bản gallery như P1078. Tên thật bị tính như một lượt không đạt để giữ mẫu số bằng 480. Chưa biết cách chọn từ hữu ích. Tái lập bằng audit.py như P1078. Không có mAP mới.
