# Tỷ lệ năng lượng thay đổi theo vị trí có gây ra chênh lệch AP?

19/12/2026 · Ext‑1 phát triển · `research/spatial-write-coupling` trên `4922e206` · Kaggle T4. [Đo trên cùng nguồn](role_readspread.txt) cho thấy ΔAP +6,673 giữa các sketch có tỷ lệ biến thiên value lớn và nhỏ, tăng tới +8,990 ở các cặp cùng số ô lặp. [Bỏ sạch trung bình](role_carrier.md) làm hại R. Để tách đại lượng thống kê khỏi thông tin của ảnh, cần thay tỷ lệ mà giữ độ dài, hai hướng và mọi chú ý.

Đặt V là 49 × 768 value không gồm bias của block cuối, ghép 12 head theo kênh. U có mọi hàng bằng trung bình V, D = V − U, ρ = ‖D‖²/‖V‖². Do U và D vuông góc Frobenius, V nằm tại một góc trên cung 1/4 tròn. Thay **chỉ** góc này bằng góc phân giác, bảo toàn tổng năng lượng

$$V_*=\|V\|_F\frac{U/\|U\|_F+D/\|D\|_F}{\sqrt{2}}.$$

Đây là bảng gần V nhất trong các bảng có cùng tổng năng lượng và hai thành phần bằng năng lượng khi hai hướng đều tồn tại. Giữ nguyên V trong trường hợp suy biến, báo số lần. Đối chứng chỉ trên sketch vì đang so cùng nguồn. Mỗi sketch đi qua một CLIP gốc, không đưa ảnh khác hoặc nhãn vào can thiệp. Đây không phải phép chọn góc hay phương pháp truy hồi. Đo với R trên 17.100 photo gốc. Đo riêng với z dùng chú ý CLS gốc gồm tự chú ý, thay đúng phần chênh của value từ 49 patch trước MLP cuối, giữ nguyên bias, mọi trọng số, prior, các tên và tỷ lệ tổng điểm. Giữ nguyên gallery z. Toàn bộ photo trùng vẫn được xét.

Giả thuyết chính là nếu tỷ lệ này trực tiếp gây phần lớn chênh qua R thì việc cố định nó phải làm giảm ít nhất một nửa chênh AP ở 2.193 cặp cùng số ô lặp, với CI95 dương cho mức giảm, và cùng chiều trên 35.852 cặp cùng nguồn. Xem z như kiểm tra tín hiệu chung giữa hai cách đọc. Cố định chiều phân nhóm theo ρ ban đầu. Cân đều nguồn trong từng lớp đủ điều kiện và cân đều 25 lớp. Đo mAP@all, mAP@200 trên đủ 14.179 truy vấn, P@100 và P@200, tác động lên các truy vấn có tỷ lệ thấp hơn hoặc cao hơn 1/2. So cả thay đổi dương và âm. Bootstrap ghép lớp 5.000 lần seed 42. Việc phá tỷ lệ có thể gây dịch miền ở đầu đọc, không khẳng định quan hệ nhân quả ngoài can thiệp hoặc mọi trị số khả dĩ. Nếu thất bại, không dò góc hoặc thêm nhánh.
