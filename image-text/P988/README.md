# P988 · Vùng photo có dự đoán được hướng sketch ngoài thành phần chung?

Loại. Trên 1.000 / 476 bộ ba sát điểm của P376, dùng nửa số kênh để xác lập hỗ trợ từ vùng photo rồi chấm nửa còn lại cho tỷ lệ thắng 44,25% [39,95, 48,50] / 50,21% [42,64, 58,39]. So với tráo vị trí chênh +1,35 [−2,10, 4,95] / +0,21 [−2,90, 3,90] điểm phần trăm. Khi ghép thêm cosine thị giác, tỷ lệ là 46,73 / 48,71%. DD đạt 48,30 / 47,84% trước ghép thêm. Không đủ căn cứ thay biểu diễn. Các kênh vẫn dùng chung đầu vào và ngữ cảnh nên đây không phải phép đo độc lập về nét bị lược.

Kế thừa thông điệp F49 từ P952b, chiếu bỏ hướng chung trong từng nửa kênh. Không tạo ảnh mới. Không đảo thứ tự gốc khi kiểm tra điểm. Điều kiện P931b, bootstrap ghép cụm lớp 10.000 lượt seed 42. Hai T4 19,88 / 11,88 giây tính cả xác minh cache. Chạy p988 sau P931b và P952b rồi report988.py. [Kế hoạch](plan.md) · [Số](effects988.csv).
