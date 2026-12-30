# P922–923 · Kiểm tra P890 bằng cách chia nhóm độc lập

Ảnh thường gây nhầm có tiếp tục gây nhầm trên lớp khác không, và N49 có sửa riêng nhóm này không? Bằng chứng ủng hộ mệnh đề đầu. Chưa đủ bằng chứng cho mệnh đề sau.

[Thiết kế P922](plan.md) · [Thiết kế P923](plan923.md) · [Phân rã](effects.csv) · [Đối chứng](transfer923.csv)

Trên hai mẫu P871, photo F49, drawing, β90, 32.875 từ, giữ toàn gallery. Dùng truy vấn của nửa lớp chẵn hoặc lẻ để xác định mỗi photo gây mất bao nhiêu AP của các lớp khác. Chia đôi trong từng lớp photo, chia tỷ lệ ở trung vị nếu hòa. Đánh giá trên nửa lớp còn lại rồi đổi vai. Đo các đóng góp cộng được vào AP của cả danh sách. Không chấm lại trên gallery rút gọn. Giữ truy vấn trắng thành một hạng riêng. Nhãn chỉ ở hậu kiểm.

|Chênh nhóm cao trừ thấp, phân nhóm DD|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|Mất AP do photo sai ở N50|5,982 [4,577, 7,570]|11,593 [7,039, 16,861]|
|AP từ photo đúng ở N50|1,554 [0,660, 2,545]|17,000 [7,686, 27,722]|
|Lợi ích riêng khi đổi N50 sang N49|0,331 [−0,101, 0,748]|0,064 [−0,947, 1,066]|
|Đóng góp thứ tự trừ dãy xác suất|0,070 [−0,182, 0,309]|−0,601 [−1,565, 0,392]|
|Lợi ích riêng nếu phân nhóm bằng N50|2,888 [2,159, 3,724]|0,941 [−0,268, 2,161]|

P922 tổng thay đổi N49 trừ N50 là +2,266 / −0,512. Ở Ext‑2, nhóm cao −0,760, nhóm thấp −0,823 và giảm truy vấn trắng +1,071. P923 tái tạo P922. Bootstrap ghép cụm lớp 10.000 lượt seed 42 có điều kiện theo phân nhóm cố định. Mẫu 1.000/840. Hai baseline có chung photo F49 nên độc lập ở truy vấn tạo nhóm và phép đọc sketch. Kết quả không chứng minh nguyên nhân. Không dùng chỉ số này để phạt photo. QB-Norm dùng query bank, nằm ngoài A/B. Bước kế là kiểm tra thông tin phụ thuộc từng cặp.

## Đối chiếu ghép cùng lớp sau P923

[Phép tính](paired923.py) và [bảng số](paired923.csv). Khi chọn nhóm bằng N50 thay cho DD trên cùng các lớp đối diện, chênh lợi ích N49 giữa hai nhóm tăng 2,557 [2,024, 3,180] / 0,877 [0,115, 1,690] điểm. Đổi từ DD sang cosine ảnh chỉ chênh 0,061 [−0,443, 0,583] / 0,091 [−0,814, 0,966]. Đây là độ nhạy của thống kê quy lỗi với phép chia nhóm. Điểm toàn danh sách không đổi. Phân tích bổ sung sau khi xem P923.
