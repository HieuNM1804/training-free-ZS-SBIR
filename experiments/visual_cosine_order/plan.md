# P178 · Độ dài trước khi cộng và chuẩn hóa sau khi cộng

Khóa 2026-12-25T20:28:02.096322. Ext‑1 phát triển, 14.179 sketch, 17.100 photo gồm bản trùng. Giữ một sketch RGB, index từng photo, mọi hạng truy hồi dùng cosine và KD. Chỉ chẩn đoán. P177 quan sát K chênh +5,345 theo hạng cố định. P173 thay thang điểm, P176 cộng trước chuẩn hóa. Chưa tách hai nguồn tương tác này trên đúng bộ ba.

Với N,D,S là ba thông điệp đã chiếu chưa chuẩn hóa của P177, viết u(x) = x / ||x||. Đối chứng T = u(D+S−N) của P177. Thay riêng độ dài ba số hạng bằng 1 để được V = u(u(D)+u(S)−u(N)). Mỗi lần can thiệp một phía. E là số ảnh sai có biên tuyến tính mD+mS−mN âm, hòa tính 1/2, chỉ đếm trong evaluator sau khi chấm. Không xếp hạng hay tính AP bằng biểu thức này. R là mẫu số theo ID của P177, n là số âm đứng trước theo KD.

K = A+B+H với A=(nV−nT)/R, B=(E−nV)/R, H=(nD+nS−nN−E)/R, lấy trung bình trên ảnh đúng rồi sketch. H đo riêng tác động của việc lấy dấu biên. B phía sketch phải gần 0 do chuẩn hóa nhân cùng hệ số dương, cho sai số trung bình tuyệt đối theo ảnh dưới 0,005 điểm. Tái lập K và 11 hàng chung theo ID. H1 chênh B photo trừ sketch dương. H2 chênh B lớn hơn tổng chênh A+H. H3 chênh B lớn hơn ở nhóm NP hạng tới 1.000 so với phần còn lại. Dùng CI95 ghép 25 lớp, 10.000 lần seed 42. Nếu H1 hoặc H2 trượt, bỏ diễn giải mẫu số cosine chi phối. Không dùng làm method hay tuning.
