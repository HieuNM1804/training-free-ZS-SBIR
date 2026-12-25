# P159 · Hai dịch chuyển bù một phần biên cosine, chưa bù thứ hạng

Giữ attention đầu đọc ở B10. Thay value bằng trạng thái ngay sau attention 11 cho photo, sketch hoặc cả hai. Chấm 14.179 truy vấn độc lập. Hiệu tương tác I là chênh lệch giữa tác động đồng thời và tổng hai hiệu riêng.

|Đại lượng|Photo|Sketch|Cả hai|I [CI95]|
|---|---:|---:|---:|---:|
|Biên cosine × 1.000|−49,26|−31,49|−48,30|32,45 [25,75, 39,15]|
|mAP|−2,41|−0,54|−2,96|−0,02 [−1,26, 1,08]|
|Ảnh đúng trong 200|−3,80|−0,74|−5,26|−0,72 [−3,33, 1,62]|
|Tỷ lệ cặp đúng KD, điểm %|−0,64|−0,29|−0,95|−0,02 [−0,68, 0,56]|

H1 đạt, H2 và H3 bị bác theo [đăng ký](plan.md). Không kết luận tương tác bằng 0. Kết quả không ủng hộ giả thuyết dịch chuyển chung là nguyên nhân đủ. Khi thay thêm key photo, mất tiếp 1,56 mAP [0,94, 2,25]. Trên phép so ảnh nguồn với âm, tương tác dương 0,48 điểm phần trăm [0,10, 0,90] nhưng đổi cả hai vẫn làm giảm 0,80. Mẫu có thể vừa chứa thông tin đúng cho ảnh nguồn vừa xếp các ảnh khác cùng lớp thấp. P161 đo trực tiếp những lỗi còn lại.

Ext‑1 phát triển. Bootstrap ghép 25 lớp 10.000 lượt seed 42. Đối chiếu từng ID với P147 và P151 ở các ô trùng. [Số liệu](decision.json) · [Cặp sửa và hỏng](../P158/README.md). Áp dụng cùng giới hạn khi KD hòa điểm như P158.
