# P1086 | Các từ gần nghĩa có chỉ ra từ hữu ích?

**Loại.** Đếm trong top 512 DD số láng giềng của từng từ có mặt trong 32 từ gần nhất theo cosine văn bản drawing, bỏ chính từ. Ở mỗi khoảng 32 hạng của phần 33–512, so từ riêng lẻ đạt 50 AP trên cả hai nửa P302 với các từ còn lại, loại tên lớp. Xét từng sketch rồi lấy trung bình AUC. Đối chứng dùng cùng từ trên các sketch khác lớp thuộc cùng nhóm, hạng lệch trong hệ số 1,1. Hậu kiểm có nhãn, không đưa đối chứng vào suy luận. Dùng research.ipynb trên Kaggle.

|Nhóm trượt cả 35 cách đọc|Ext‑1|Ext‑2|
|---|---:|---:|
|AUC trước ghép|48,38|51,05|
|Số sketch đủ ghép|88/136|84/92|
|AUC ghép|50,47|50,15|
|Cùng từ ở lớp khác|48,44|50,61|
|Chênh lệch và CI 95%|2,03 [−0,41, 4,60]|−0,46 [−3,76, 3,14]|

Toàn mẫu có ghép đạt 54,86 / 53,46, cũng không vượt đối chứng một cách chắc chắn. CI bootstrap lớp neo 10.000 lần seed 42, giữ cố định nhóm cho từ. Chạy collect.py với cache P1066 và P1078 rồi audit.py như P1082. Không có mAP mới.
