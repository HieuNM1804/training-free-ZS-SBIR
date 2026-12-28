# P479 · Đổi bản vẽ cùng ảnh nguồn

Giữ hai từ ngoài tên lớp trong xung đột P478. Với mỗi bên, thay truy vấn bằng một bản vẽ khác cùng nguồn. Tính xác suất biên logit nghiêng đúng chiều trên mọi cặp thay thế. Không gộp đặc trưng. Đơn vị là điểm phần trăm và đây là hậu kiểm có nhãn.

|Bản thay thế|Ext-1|Ext-2|
|---|---:|---:|
|Tên vẫn sau 512|+2,24 [1,85, 2,64]|+4,30 [2,85, 5,65]|
|Không ràng buộc|+12,23 [11,18, 13,66]|+11,23 [9,84, 13,02]|
|Cả hai tên vào 32|+21,46 [20,09, 22,93]|+20,00 [18,21, 21,78]|

Không đạt ngưỡng chính 5 điểm ở cả hai. So với gốc trên cùng tập có bản thay thế ở từng hàng. Khác tập nguồn giữa các hàng nên không lấy hiệu để suy ra tác động của tên đúng. Bootstrap 10.000 lượt theo lớp neo, đối tác cố định. P478 trùng cả bốn tỷ lệ và số cặp. Nguồn chỉ dùng sau suy luận. Cache P308 và P478 trên Kaggle, chạy prepare.py một lần, run.py check để tải nếu cần rồi report.py. [Bảng](results.csv).
