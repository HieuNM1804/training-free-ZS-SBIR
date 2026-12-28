# P423 · Đổi cả ảnh và nhóm lớp đối thủ

Hậu kiểm dùng nhãn trên 3.253 / 3.910 sketch của P416. Chọn từ trong 32 từ DD trên nửa gallery A, với một nửa số lớp đối thủ. Trên nửa B, đo xác suất ảnh đúng thắng ảnh sai của các lớp đối thủ còn lại, hòa tính nửa. Đảo cả vai trò nửa ảnh và nhóm đối thủ. Trung bình đều theo lớp đối thủ rồi theo sketch. Đơn vị là điểm phần trăm AUC, không phải mAP. CI 95% ghép theo lớp đích, 10.000 lượt seed 42, điều kiện trên một cách chia.

|Thước đo|Ext-1|Ext-2|
|---|---:|---:|
|AUC chấm chéo|92,394|92,854|
|So với từ đầu|+22,354 [19,508, 25,612]|+18,666 [15,222, 23,177]|
|So với kỳ vọng chọn đều|+24,640 [22,417, 26,961]|+21,113 [17,203, 26,319]|
|Đổi nhóm đối thủ trừ giữ nhóm|−1,512 [−1,819, −1,264]|−1,417 [−2,219, −0,828]|

Các từ được chọn theo nhãn còn hữu ích khi thay lớp đối thủ. Chưa có bằng chứng thuật toán chỉ dùng sketch tìm được chúng. AUC có thể cao trong khi top 200 còn lẫn nhiều ảnh sai. Kiểm tra nhân 8 giữ nguyên AUC. Lần đầu dùng 7x+1 tạo hòa do làm tròn, ảnh hưởng AUC tối đa 4,17e−6 ở lát kiểm tra. Giữ factor_initial.py để tái hiện. Chạy launch.py, fetch.py, report.py sau P301, P302, P376 và P422. Xem transfer.csv.
