# P849 · Suy ngược độ lược bỏ bằng một cung trên mặt cầu

P846–848. Bản vẽ có thể lược chi tiết theo một hướng, độ lược chưa biết. So khớp từng từ với cung x cos θ + u sin θ, θ từ 0 đến π/2. x là P376, u là hướng tiếp tuyến đơn vị của phần attention vượt đều tại x. Cực đại hóa cosine trên cung rồi softmax β90. Không fit. Khác P310 chỉ lấy attention, P813 xóa patch và P217 nón của thứ tự. Kế thừa phân rã của Gandelsman et al. 2310.05916 và phép chiếu lên nón lồi, chưa tuyên bố mới.

Một RGB P767, photo DD đủ. So DD, P376, đảo hướng, chỉ u, dịch attention, giữ dãy xác suất. Kỳ vọng sửa nhiều hơn phá cặp photo, tăng ròng đúng top 200 và tăng AP khi tên bị trượt. Bỏ nếu kém +2/+1,5 so hai mốc hay CI không dương trên hai tập, không hơn đảo và dịch. Bootstrap lớp 10000 seed 42.
2026-12-29T12:02:12.7639435+07:00
## P850 · Đổi riêng điểm cắt

Khóa P849, không đổi thuật toán. Chấm lại cả hai chuẩn @all và @200 trên từng split, kiểm tra khớp AP đã công bố trên mẫu, tách hiệu ứng đổi điểm cắt khỏi thay tập. Đo nhóm có từ, mất tên, không có tọa độ tên và số lần sửa/hỏng thứ tự. Chỉ phân tích, không thay tiêu chuẩn chính. Bootstrap lớp ghép cặp seed 42 10000 lượt.
2026-12-29T12:05:42.6386349+07:00
## P851 · Phân bố theo lớp, hậu kiểm

Đo thay đổi top 200 và hai loại AP cho từng lớp, giữ toàn bộ lớp khi báo kết quả chính. Kiểm tra liệu một lớp có chi phối số ảnh rời top 200 bằng cách báo khoảng dao động leave-one-class-out. Không dùng để thiết kế theo tên lớp.
2026-12-29T12:09:58.0712376+07:00
