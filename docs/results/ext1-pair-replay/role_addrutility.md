# Giá trị truy hồi của tên nhạy với một vị trí

23/12/2026 · `research/single-address-evidence` từ `4922e206` · Sketchy Ext‑1 phát triển · [Kế hoạch](role_addrutility-plan.md) · [Dữ liệu đầu vào và MVP](role_minstream.md) · [Bảng](role_addrutility.txt) · [Mã](../../../experiments/ext1_pair_replay/role_addrutility_report.py).

Với mỗi tên hạng 2–32, lấy độ giảm log xác suất lớn nhất khi bỏ một vị trí ở attention cuối. Trừ trung bình độ giảm của hai tên kề. Dự đoán nếu hiệu này dương, xóa tên trung tâm sẽ gây mất AP lớn hơn trung bình xóa hai tên kề. Dùng kết quả xóa từng tên đã lưu. Lấy dấu dự đoán nhân chênh chi phí AP thực tế rồi trừ kỳ vọng khi ghép với dự đoán của truy vấn khác cùng hạng. Đây là thống kê chẩn đoán trên 439.549 bộ ba mỗi hệ, không phải mAP cải thiện. Bootstrap 5.000 lần trên 25 cụm lớp của trung bình theo truy vấn, seed 42. Kỳ vọng đối chứng tính một lần trên toàn bộ mẫu.

| Hệ | Dự đoán đúng dấu | Chênh có trọng số theo AP [CI95] | Lớp dương | Hạng 2–10 | Hạng 11–32 |
|---|---:|---:|---:|---:|---:|
| B1 |51,33%|0,101 [0,031, 0,176]|18/25|0,259|0,037|
| Z |51,78%|0,141 [0,079, 0,218]|23/25|0,272|0,088|

Thử hậu nghiệm nội suy giữa hai tên kề theo khoảng cách logit gốc cho 0,095 và 0,138. Cận theo sai số tính AP của phép nội suy có cùng dấu. Độ nhạy gắn với giá trị của một số tên có ảnh hưởng lớn nhưng khả năng phân biệt từng tên yếu. Hai phía của so sánh dùng chung truy vấn và thứ tự tên. Không suy ra quan hệ nhân quả, không khẳng định một địa chỉ tương ứng một nét, không dùng làm quy tắc đổi điểm. Hai MVP đều bị loại trên toàn bộ 14.179 truy vấn và 17.100 ảnh giữ nguyên, xem thêm [ràng buộc CLS](role_capcls.md). Không thay baseline hoặc chạy trên bộ độc lập.
