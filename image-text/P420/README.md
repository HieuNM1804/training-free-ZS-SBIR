# P420 · Chọn một từ ở hạng cố định

Đối chứng hậu kiểm P302, P376. Lấy trung bình AP từng sketch trên hai nửa gallery. Chọn lại hạng tốt nhất khi bootstrap cặp theo lớp 10.000 lượt, seed 42. Trên nhóm có tên nhưng cả bốn cách đọc đều trượt top 32, hạng 1 có AP trung bình cao nhất trong 32 hạng ở hai split.

|Nhóm khó|Ext-1|Ext-2|
|---|---:|---:|
|Số sketch|3.253|3.910|
|DD cùng nửa gallery|31,844|41,536|
|Chọn từ ở hạng cố định tốt nhất|18,555|27,483|
|Chênh và khoảng phân vị 95%|−13,288 [−15,568, −11,295]|−14,053 [−19,229, −8,964]|

Mọi phân bố chọn một hạng ngẫu nhiên độc lập với sketch đều cho kỳ vọng AP là tổ hợp lồi của 32 trung bình này. Chặn trên không áp dụng cho điểm dot của cả phân bố hoặc bộ chọn phụ thuộc sketch. Đây là phân tích thăm dò, không phải điểm chuẩn. Tái lập bằng report.py và bounds.csv.
