# P626–629 · Đầu attention nào mang tín hiệu lặp lại giữa các bản vẽ?

Trên tập tham chiếu 83 lớp, tách 12 đóng góp từ sketch ở lớp cuối trước khi chuẩn hóa tổng, dùng cùng FP photo. Chênh biên tới ảnh đúng khác nguồn trừ ảnh sai là tổng đúng của 12 đóng góp. Trọng số 1/(16r) của P623 chỉ dùng trong hậu kiểm. Chạy `report626.py`, `report627.py`, `report628.py`, `report629.py` với các NPZ, seed 42 và bootstrap cụm lớp 10.000 lần. Lượt `d626` đầu chạy khi chưa trích xuất xong, dùng `d626v` sau khi đủ cả hai phần.

[P626](results626.csv) và [P627](results627.csv) cho thấy head 7 (đánh số từ 0) làm biên của bản vẽ cùng nguồn thiệt nhất kể cả sau chiếu bỏ thành phần dọc hướng truy vấn. Nhưng chính head này đóng góp biên đúng lớn nhất trước khi giới hạn ở lỗi. Bỏ nó mất 3,19 điểm AP [−4,37, −2,03]. Chọn trên nửa lớp chẵn và đo ở lớp lẻ mất 3,40 điểm, đảo vai mất 2,99. Không phát triển quy tắc bỏ head.

[P628](results628.csv) đo độ tương đồng sau vận chuyển song song các thành phần tiếp tuyến. [P629](results629.csv) cho thấy trên 12.802 cặp đúng, chênh với ảnh sai là −0,0063 khi ghép ở cosine chính truy vấn và +0,0181 khi ghép bằng sketch khác cùng ảnh nguồn. Các ảnh sai và biên cosine thay đổi theo phép ghép. Chưa thể kết luận sự đồng thuận có hại.
