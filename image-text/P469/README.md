# P469 · Kiểm tra hiệu ứng riêng của sketch khi tách token

Đã tái lập P468 từ đầu trên Kaggle offline. Trên 1.000 / 840 sketch, AP, P@200, hit@32 và lớp trùng từng phần tử ở tất cả cấu hình. Chỉ dùng thông tin nhãn sau khi chấm. Với một từ ở hạng DD sau 512, so mức cải thiện log₂(hạng cũ/hạng mới) với cùng từ ở sketch khác lớp, hạng chênh tối đa theo hệ số 1,05. Đối chứng có tối đa 10 sketch cho mỗi truy vấn.

|Thống kê|Ext-1|Ext-2|
|---|---:|---:|
|Ghép được|110/132|132/160|
|Mức tăng log₂ tương đối|+0,629 [0,088, 1,173]|+0,810 [0,325, 1,433]|
|Số ca vào top 32 trong mẫu ghép|3|3|
|Lợi thế trúng 32, điểm %|+2,55 [−0,16, 6,32]|+0,23 [−5,52, 3,64]|

Có dấu hiệu dịch chuyển phù hợp từng sketch nhưng chưa đạt tiêu chí cho top 32. Phần cải thiện log₂ tương đối có thể xuất phát từ từ sai bị đẩy xuống. Kiểm tra bổ sung bằng hệ số 2 thu được đủ mọi ca, lợi thế trúng 32 ở Ext-2 vẫn chứa 0. Bootstrap 10.000 lượt lớp đích, seed 42, đối chứng cố định. Giữ quyết định loại P468. Mọi số ở đây là chẩn đoán, không phải mAP của method.

Ở phiên mới dùng `cold.py`, `recover.py`, `replay.py`. Ở phiên còn P468 sẵn, chạy `run.py launch`, `run.py check` rồi `report.py`. Mã và đầu ra đã khóa được xác minh bằng SHA-256. [Số liệu](matched.csv).
