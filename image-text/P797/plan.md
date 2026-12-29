# P797 · Sự lược bỏ và thông tin từ khối xác suất chung

Chẩn đoán hậu kiểm. P573 thử hạ riêng từ đầu photo, P574 tập lồng ở sketch, P681 xét ảnh hưởng không gian phía photo. Chưa rõ khi giữ các từ có bằng chứng trên sketch, việc photo phân phối xác suất cho phần còn lại làm ảnh đúng xếp thấp hay đóng vai trò phủ quyết ảnh sai. Không giả định mọi từ ngoài tập là nền. P784 có 1.926 / 2.331 sketch đã có hit nhưng AP dưới 50.

Gọi q,p là hai posterior P376. Chọn A = {i có q_i > 1/V}, V=32875. Đặt X=sum_A p_i, Y=sum_A p_i q_i / X. Khi ấy dot = XY + sum_ngoài p_i q_i. Giữ đủ gallery gốc. So DD, P376, XY, Y và X. Khóa trước kết quả. Nếu Y hơn XY trên cả hai split với CI95 dương, kiểm tra tiếp loại bỏ bằng chứng phủ quyết. Nếu kém, phân biệt việc mất mẫu số với mất từ trong tử số. Đối chiếu AP, P@200, ảnh đúng vào ra 200, số đảo sửa và phá trên toàn bảng mỗi lượt. Đo khối còn lại do các cặp đúng bị phá khi bỏ X. Cùng mẫu P767 1.000/840 truy vấn, bootstrap lớp seed 42, 10.000 lần. Không tối ưu ngưỡng. Chỉ nhãn hậu kiểm. Không dùng TU.
2026-12-29T05:07:12.7945474+07:00
