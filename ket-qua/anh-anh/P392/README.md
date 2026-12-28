# P392 · Đối chứng cùng góc dịch chuyển

Đầu mút DD và hướng bất biến khớp P391 từng AP và hit. Độ lệch cosine dưới 1,1e−7. So với đối chứng hoán vị ghép góc, chênh −8,172 [−11,103, −5,312] / −4,557 [−8,894, −0,423]. So với trung bình hai đối chứng Gaussian đối nhau, chênh −9,005 [−11,613, −6,496] / −5,137 [−9,270, −0,438]. Đối chứng Gaussian ngược riêng ở Ext-2 cho −4,996 [−9,460, +0,521]. Không đạt điều kiện mọi CI đều âm. Chưa kiểm soát độ thay đổi logit.

Dùng cùng pilot P391, 10.000 bootstrap cụm lớp, seed 42. Chạy launch.py, fetch.py, report.py, deep.py và paired.py trên cache P383. Chỉ lấy trung bình AP khi hậu kiểm.
