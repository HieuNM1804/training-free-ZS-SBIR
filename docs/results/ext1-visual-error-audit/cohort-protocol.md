# Phần AP lấy lại có đến từ những photo sai thường đứng cao?

Chẩn đoán sau [đối chiếu hình học theo nguồn](crossed-protocol.md). Kết quả đã biết gồm cả mAP và các hiệu hình học. Không dùng các tập con này để thay đổi đặc trưng hay thứ hạng. Giữ nguyên 14.179 sketch và 17.100 photo gồm mọi bản trùng. Không sử dụng mô hình mới, không đổi thước đo hay thử ứng viên bổ sung.

Dùng đúng ba nhóm của [phân tích gánh nặng lỗi trước](burden.md). Chọn 10% trong từng lớp photo bằng chi phí AP của **baseline fixed** ở nửa nguồn kia, kể cả khi so sánh hai cấu hình khác. Giữ nguyên cách chia khối lượng ở ngưỡng hòa điểm. Không chọn lại ảnh cho từng phương pháp.

- Ảnh sai thường đứng cao cho một lớp truy vấn cụ thể.
- Ảnh sai thường đứng cao cho những lớp truy vấn khác, loại lớp đang xét và lớp đúng.
- Ảnh đúng thường bị bỏ sót trong chính lớp của nó.

Dùng lại phân bổ chi phí $1/(P r_j)$ cho cặp đảo ở từng thứ hạng đã lưu. Có hai cách gán cùng chi phí theo phía dương hoặc âm, tuyệt đối không cộng chéo các cách gán. Gọi $L_0,L_1$ là tổng chi phí trước và sau. Với nhóm cố định A đặt

$$
E_A=100\left[(L_{0,A}-L_{1,A})-\frac{L_{0,A}}{L_0}(L_0-L_1)\right].
$$

E là mức lấy lại vượt kỳ vọng nếu cải thiện đồng đều theo phần lỗi trước đó. Nếu E âm, nhóm nhận ít lợi ích hơn tỷ lệ cũ. Không chia cho mức tăng AP vì chênh lệch giữa hai bản có thể gần 0. Tính theo từng nửa kiểm tra rồi gộp theo số truy vấn để giữ đúng mAP. So kết quả với mốc đã công bố ở cùng thang điểm. Đối chiếu phụ cân bằng theo nguồn để tái tạo tỷ lệ cũ. Bản chính phải khớp AP theo từng truy vấn với bản lưu, sai số tuyệt đối không quá 0,000001.

Dùng bốn cặp đã khóa ở [kiểm tra hình học](crossed-protocol.md) và ba nhóm trên. Báo 12 khoảng đồng thời Bonferroni 95% theo 25 lớp truy vấn, seed 42, 50.000 lần lấy mẫu lại, tính lại tỷ lệ trong mỗi mẫu. Chỉ kết luận sửa sai tập trung vượt mức cũ cho một nhóm nếu cả hiệu lấy lại thực tế và cận dưới E dương. Đây là đánh giá có điều kiện theo gallery, lớp và phép chia nguồn hiện tại. Không xem dữ liệu đối chứng có nhãn là cơ chế truy hồi.
