# P1087 | Có bao nhiêu từ cùng mô tả vật thể?

**Loại.** CLIP ViT-B/32, N49/F49, một sketch mỗi lần, 300 / 252 sketch, toàn bộ photo. Xét hạng của 32 từ đầu photo bên sketch. Tính tỉ số khả năng khi một tập con chưa biết nằm ở đầu danh sách so với khi chọn đều, lấy trung bình theo kích thước và độ sâu. Xem [giả thuyết](plan.md), [mã](image/experiments/one_sketch/worker.py), [kết quả](scores.csv) và [đối chứng](effects.csv).

|Phép thử|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|P376|75,18|80,06|
|DD|75,37|79,13|
|Một từ|71,37|69,84|
|Tập con|65,35|68,55|
|Cả 32 từ|54,42|66,62|
|Đảo từ|4,67|6,10|

Tập con trừ P376 giảm 9,84 điểm [−13,72, −6,44] / 11,51 [−17,44, −5,56]. CI lớp 10.000 lượt, seed 42. Hạng từ làm mất độ lớn cosine, các từ có thể phụ thuộc nhau. Chưa tách được hai nguyên nhân này. exact.py kiểm tra bảng tra với 1.079 tập nhỏ. Hai tệp zip được xác minh sau khi hai lượt tải ban đầu trùng nhau. Đổi thứ tự photo làm dao động metric tối đa 0,034 điểm ở kiểm tra sát hòa. Chạy report.py ph1087a và rank_check.py để kiểm tra.
