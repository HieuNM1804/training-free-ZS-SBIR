# Hai cách xếp hạng có cùng bị một lớp sai đánh bại?

Hậu kiểm toàn bộ sketch, tách [hai nửa photo](STABLE_TERMS_PROTOCOL.md). Trên A tìm lớp sai xuất hiện nhiều nhất trong top 200 của FP và P376, phá hòa theo hạng đầu. Giữ riêng những ca hai bên chọn cùng lớp sai, lớp đó nhiều hơn lớp đúng ở cả hai.

Dùng nhãn trên A chọn giữa FP và 49 patch theo AUC trước lớp sai, chấm AP trên B rồi đổi vai. So chọn bằng AP trên A, gần FP và AUC trước lớp sai ngẫu nhiên. Đo riêng phần tăng toàn tập nếu chỉ sửa nhóm chung. Nếu chọn theo AUC cũng không tăng 5 so FP, dừng cơ chế chọn chỉ dựa vào một đối thủ.

Không dùng đối thủ hay nửa khác để suy luận.
