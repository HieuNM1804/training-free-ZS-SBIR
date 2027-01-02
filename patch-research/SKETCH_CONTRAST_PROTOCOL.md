# Từ nào cần toàn bộ sketch?

[Patch đơn](LOCAL_ENVELOPE_RESULTS.md) kém Q và [ít bổ sung lớp](PATCH_RIVALS_RESULTS.md). Thử dùng chúng để nhận ra từ có thể xuất hiện chỉ từ một phần của hình. Mượn đối chiếu log xác suất từ [ACL 2023](https://aclanthology.org/2023.acl-long.687/) và [VCD](https://arxiv.org/abs/2311.16922), dùng chính đầu đọc patch, không tạo ảnh mới.

Gọi Q là phân bố P376 của sketch, R là phân bố từ khi rút đều một trong 49 patch FP. Giữ tất cả từ, chấm Q²/R sau chuẩn hóa với B. So P376, FP, Q², tráo ID trong R, thay R bằng FP, chỉ đổi thứ tự. Dừng nếu kém P376 hoặc tráo, hoặc chọn giữa kết quả và P376 không đủ +5. [Điều kiện](GOAL.md).
