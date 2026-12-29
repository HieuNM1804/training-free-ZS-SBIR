# P681 · Cạnh tranh giữa từ theo vùng của photo

Zero-data, CLIP đóng băng. Mỗi ảnh RGB đọc một lần qua cache P614 và P630. R là 49 đóng góp sau chiếu vuông góc trục ảnh, h_i là hướng của R t_i. Từ có bản đồ vùng gần trực giao được phép cùng nhận điểm cao. Thay p_i bằng p_i/(h_iᵀ M h_i) với M = Σ_j p_j h_j h_jᵀ. Tính trên tất cả 32.875 từ, không xây ma trận vuông theo số từ. Kiểm tra trên 51 từ, sai số tối đa 2,78e−17 bằng FP64. Sai số chấm một photo riêng so với lô dưới 6,5e−7. Chưa kiểm tra bất biến đầy đủ theo thứ tự gallery, không công nhận kết quả benchmark.

Trên 2.656 sketch tham chiếu với 1.328 photo, mAP@all 54,072 so với DD 55,134. Chênh −1,062 [−1,751, −0,357]. Đảo vai đạt 54,849, khoảng tin cậy của chênh chứa 0. Đảo vai cho chênh log tại các cặp ghép sát +0,040 [0,023, 0,058]. Trung bình có điều kiện theo điểm gần nhau không đủ dự đoán mAP. Loại cả hai theo [kế hoạch](plan.md). [AP](results681.csv) · [Ghép sát](matches681.csv). Chạy report681.py với P575. Dùng topk trên score chưa đổi thang, sai lệch AP với DD lịch sử trung bình dưới 0,005 điểm, tối đa 1,60 điểm trên một truy vấn. P682 kiểm tra cùng thang.

## P682 · Vì sao sửa nhiều cặp hơn vẫn có thể mất AP?

Đối chứng đảo vai P681 trên 2.656 sketch, 16 photo đúng mỗi sketch. Gọi H(r) là số photo đúng trong r hạng đầu, T(n) = n(n+1)/2. Với m photo đúng, AP@all bằng tổng T(H(r))/(m r(r+1)) tới cuối gallery cộng T(m)/(m N). Hiệu AP của hai cấu hình có cùng m không còn hạng tử cuối. Hiệu tổng số cặp đúng–sai được sắp đúng bằng tổng hiệu H(r). Dùng cùng thứ tự hòa điểm của từng lần chấm. Đây là phép lấy tổng từng phần. Nó phân rã theo biên hạng và không gán danh tính một cặp cụ thể cho từng hạng.

Đảo đúng ròng 52.365 cặp, nhưng 55.568 đơn vị chênh lệch H đến từ r > 200, đóng góp +0,01050 điểm. Tại r ≤ 50 mất 3.628 đơn vị và −0,30216 điểm, riêng r từ 6 tới 16 là −0,16175 điểm. Khoảng tin cậy theo cụm lớp chứa 0 cho các hiệu AP này. Dùng cùng phép đổi thang để chấm sau chuẩn hóa L1 cho hiệu −0,28389 thay vì −0,28496. Không kết luận có giảm trên quần thể.

Chạy report682s.py và report682r.py. [Bảng chính](results682r.csv). Sai số AP so với P681 dưới 8,5e−8 sau khi dùng lại lô 8 photo. Sai số phân rã dưới 1e−12 với cả hai thang. Có giữ bản nháp p682, v và w. Bản đầu khác lô, v và w dùng đường nội suy và có sai số khi nhiều điểm giao sát nhau. Chỉ dùng tổng số cặp ròng để kiểm tra chéo. Cách gán cặp theo đường đi w và theo thứ tự s không giống nhau. Không dùng chênh theo khoảng điểm của chúng để kết luận nguyên nhân.
