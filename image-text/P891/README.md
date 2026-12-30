# P891–P892 · Khi có nhiều bản vẽ từ một ảnh nguồn, liệu lỗi truy hồi có lặp lại?

Chỉ D, 83 lớp tách rời hai tập phát triển. Hai nửa chẵn và lẻ có 668 và 656 nguồn, ba bản vẽ mỗi nguồn. Không biết có khác người vẽ hay không. Giữ 1.328 ảnh trong mọi bảng hạng. Ảnh nguồn được loại khỏi vai trò ảnh đúng khi phân tích sau chấm. CI 95% theo lớp, ghép cặp, 10.000 seed 42, cố định gallery. [Thiết kế](plan.md) · [P891](effects.csv) · [P892](plan892.md) · [Phân rã](parts892.csv).

P891 ban đầu nhóm ba sketch khi nhân ma trận dẫn tới sai khác thứ tự và dừng trước phân tích. Bản b tái lập đúng toàn bộ thứ hạng P885 theo từng sketch. Với các cặp kẹp sát điểm, chênh chỉ số tập trung từ của dương so âm ở N49 là −0,0149 [−0,0313, 0,0016] và −0,0372 [−0,0488, −0,0247]. Loại giả thuyết từ đơn chi phối. Khi tránh nguồn của cả truy vấn và ảnh dương, lợi thế lặp từ cùng nguồn trừ tráo vòng là −0,0039 và −0,0062. Không đạt tiêu chí.

P892 thay đối chứng vòng bằng trung bình tất cả nguồn khác cùng lớp trừ nguồn ảnh dương. Trừ tâm mỗi bản theo log điểm trung bình trên photo khác lớp. So hai bản còn lại cùng nguồn với đối chứng, trọng số mỗi lỗi bằng 1/(16 × hạng dương), chuẩn hóa theo tổng trọng số. Các hàng dưới tính bằng **log điểm**, không phải điểm mAP.

|N49 ở sketch, F49 ở photo|Chẵn|Lẻ|
|---|---:|---:|
|Thay đổi ở dương|−0,3045|−0,2673|
|Thay đổi ở âm|+0,1793|+0,1948|
|Chênh biên dương trừ âm|−0,4838 [−0,6375, −0,3504]|−0,4620 [−0,6021, −0,3404]|
|Chênh biên, chỉ các cặp sát điểm|−0,1501|−0,1811|

DD cũng âm ở cả hai nửa. Đóng góp phía dương lớn hơn theo ước lượng điểm nhưng CI chênh độ lớn chứa 0 ở nửa lẻ N49. Bình quân đều mọi cặp cho 0 theo thiết kế. Kết quả có điều kiện theo lỗi đã chọn, chưa chứng minh quan hệ nhân quả. Dùng P609 và P613 làm đối chiếu cũ. Không dùng thống kê này khi truy hồi.

## P893–895 · Kiểm tra khi chuyển cách đọc

P893 dừng do lỗi kích thước, P893b bỏ dòng gán cũ. So với tráo nguồn, phần riêng của N49 trừ F49 khi chọn lỗi theo N50 tăng 0,0145 / 0,0169 log biên. Khi đổi sang âm log hạng, hai CI chứa 0. Tỷ lệ sửa ròng trừ tráo nguồn trên lỗi F49 là −0,030 / +0,099 điểm phần trăm, hai CI chứa 0. Bác bỏ hiệu ứng đặc thù nguồn. [Log điểm](parts893.csv) · [Hạng](parts894.csv) · [Đảo cặp](parts895.csv).
