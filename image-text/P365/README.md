# P365 · Kiểm định chuẩn của hướng đọc từ

Loại. Trên 40 sketch mỗi lớp P350, chia biên cho chuẩn hướng đọc của từ đạt 72,184 / 71,097 mAP, giảm 4,239 / 3,411 so với DD. Không thêm tên đúng nào và mất 228 / 144. Nhân ngược tăng ròng 23 / 34 tên nhưng không cứu tên ngoài hạng 512. Chênh mAP +0,967 [−0,588, 2,707] / −2,746 [−7,971, 0,882]. Đối chứng chỉ thay độ lớn bằng khớp RMS giảm 0,017 / tăng 0,005.

Chẩn đoán bổ sung ở Ext-2. 44 ca thêm tên khi nhân ngược đóng góp +0,334, 10 ca mất tên −0,125, 120 ca thiếu tên trong từ điển −2,187. Riêng 40 sketch songbird giảm 45,97 AP, tương đương −2,189 mAP toàn mẫu. Đây là phân tích sau khi chấm. Không có luật riêng theo lớp. Xem groups.csv và classes.csv. Không suy ra mọi lớp thiếu tên đều bị hại.

Chạy launch.py, fetch.py, report.py và groups.py trong môi trường P353, chỉ dùng đặc trưng DD của mỗi sketch tại đầu vào. Mã ở đây là phép thử trên cache chẩn đoán, chưa dùng làm phiên bản triển khai. AP của DD khớp P350 từng sketch, giữ cả ảnh trùng. Các số trên hai split Sketchy có tính phát triển. Không dùng TU-Berlin.
