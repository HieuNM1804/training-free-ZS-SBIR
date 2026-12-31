# P1123 | Các lớp có mAP thấp và nhầm lẫn

Bốn lớp có mAP P376 dưới 50 gồm ray ở Ext‑1 và saw, raccoon, bat ở Ext‑2. Chúng chiếm 8,22% / 35,25% phần thiếu hụt so với 100.

Hậu kiểm toàn bộ P1052 và V114. Đặt ngưỡng mô tả 50 sau khi xem điểm. Cột p200 là tỷ lệ ảnh đúng trong top 200. p200.csv ghi tỷ lệ ảnh sai theo nhóm. Cột tên sai chỉ đo 40 sketch mỗi lớp trên 23 / 18 tên ánh xạ được ở P1111. pairs.csv dùng 100 trừ AUC trên hai nửa ảnh nguồn khác từ P1095. Lớp bị gọi nhầm nhiều nhất có thể khác lớp thường thắng ảnh đúng. Không dùng nhãn khi truy hồi.

Chạy audit.py với đối số là đường dẫn ket-qua/visual-2/V114/full1 từ kho visual2-evidence. Tên và số mẫu đã đối chiếu với check.json và nhãn từng truy vấn.
