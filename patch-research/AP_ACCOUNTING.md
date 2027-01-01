# Điểm trung bình và thứ tự ảnh đúng

Phân tích giải thích sau kết quả ở `c1018ade` và `5dded90c`. Không thay phương pháp, không dùng nhãn khi truy hồi thực tế. Chỉ so trên cùng QG với năm hoán vị dùng nhãn đã có.

Với M ảnh đúng và e_r ảnh sai trước ảnh đúng thứ r, AP toàn danh sách bằng

$$AP=\frac{1}{M}\sum_{r=1}^M\frac{r}{r+e_r}.$$

Mỗi nửa đóng góp đúng tổng các hạng của nó chia M. Nửa đầu gồm r đến phần nguyên của M/2. Nửa sau gồm phần còn lại. Phân đôi là quy ước chẩn đoán đối xứng, không dùng để xếp hạng. Đây là thứ tự giữa các ảnh đúng, khác với cắt ở vị trí 200 trong gallery.

Giả thuyết cụ thể là sau khi giữ cùng chiều truy vấn và cùng phép bình phương, điểm đúng trừ điểm sai trung bình vẫn cao hơn với lân cận gốc, nhưng lợi ích AP của hoán vị đến nhiều hơn từ nửa sau. Đo chênh lệch gốc trừ hoán vị trên từng sketch. Đòi khoảng 95% theo lớp của hiệu khoảng cách điểm dương và của đóng góp AP nửa sau trừ nửa đầu âm trên cả hai split. Nếu không, chỉ báo phần phân rã định lượng. Đối chiếu tổng với AP đã công bố ở từng seed. Phân tích hậu nghiệm không xác định nguyên nhân nhân quả, không dùng để chọn siêu tham số. Khoảng theo lớp ghép cặp, 10.000 lần, seed 42. Dữ liệu thăm dò không được xem là kiểm định độc lập.
