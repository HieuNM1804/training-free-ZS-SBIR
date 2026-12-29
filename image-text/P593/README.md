# P592–P596 · Độ nhạy vị trí trên DD và số ảnh đúng trong top 200

Đã loại cách thay đồng loạt Route bằng fixed-prefix (FP). Hai mẫu P575, mỗi lớp 40 truy vấn, đủ gallery. CI theo lớp 10.000 lượt seed 42, dùng để khám phá.

P592 cố định góc 15 độ trong không gian FP, di chuyển về hướng tráo chuẩn đóng góp patch. Can thiệp sketch trừ photo là −1,68 / −2,62 điểm. P593 đưa thay đổi vào trước residual, MLP và LN rồi chấm qua từ. Cùng chênh lệch còn −0,19 [−0,89, +0,51] / −0,73 [−1,95, +0,41]. Góc sau đọc Route khác 15 độ. [P594](contrast594.csv) cho thấy chuyển cùng FP sang text đổi chênh này +1,31 / +3,01 điểm. Trên Route hiệu ứng không ổn định. Không thể quy hết cho riêng text.

[P595](ab595.csv) thay photo bằng FP và giữ sketch DD tăng 2,17 / giảm 3,24 điểm. Ở cùng @200 còn +0,22 / −3,24. Thay cả hai giảm 10,39 điểm ở Ext‑2. [P596](counts.csv) thấy số photo đúng trong 200 hạng đầu giảm 144,66 xuống 125,66. Tách AP chính xác thành kỳ vọng nếu đảo thứ tự ngẫu nhiên trong top 200 giữ số ảnh đúng và phần dư. Chênh hai số hạng là −9,44 và −0,95. Đây là phân rã mô tả, không phải hai nguyên nhân độc lập. [Công thức](p596.md).

Tái lập từ NPZ bằng report.py, contrast.py, factorial.py, cutoff.py và counts.py. Kiểm tra với P581/ab592 và P574/terms. Dữ liệu chéo DD và FP trong mỗi split có cùng idx và nhãn. Không dùng kết quả này thiết kế theo TU.
