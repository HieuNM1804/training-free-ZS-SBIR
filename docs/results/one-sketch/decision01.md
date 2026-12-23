# P01 — đóng hướng chặn từ ngoài top 32

Pilot thăm dò Sketchy Ext-1 150 sketch, 25 lớp, seed 42, đủ 17.100 photo. Kết quả: Z 72,520 → 71,184 mAP@all; chênh −1,336 điểm (bootstrap ghép lớp 10.000 lượt, KTC 95% [−2,416; −0,384]); trung bình 4,253 ảnh đúng vào và 9,127 ra khỏi top 200. Cả bốn đối chứng đều thua Z. Không có bằng chứng ủng hộ can thiệp. Không suy ra từ riêng không bao giờ gây lỗi. Không dò K. Đối chứng hoán vị mặt nạ phụ thuộc thứ tự gallery nên chỉ là phép thử âm. Không dùng pilot để so với mốc toàn split.

Kiểm chứng: hai tiến trình, mỗi sketch một khung RGB, thử A–B–A và từ chối khung giả hai ảnh; xem sq_go01/audit.json. Worker chặn mở file sau khi nạp tài nguyên. Khi thoát, PyTorch không đọc được tabulate cho báo cáo thời gian; mã thoát 0, đầy đủ 150 dòng, SHA-256 đã kiểm tra. Chưa kiểm tra khởi động mới hoặc hoán vị photo. Không dùng TU. Tiếp theo: can thiệp sketch thay vì làm phẳng photo.
