# Đổi nhóm từ hay đổi thứ tự?

[Giữ từ đầu và dãy xác suất Q](PATCH_TEXT_FACTOR_RESULTS.md), lấy thứ tự patch đã đổi chỗ từ đầu làm đối chứng. Giữ nguyên ô chọn bằng AP text ở A, chấm B, đảo vai. Mốc 32 theo [nghiên cứu trước](TAIL_WEIGHT_LIMIT_PROTOCOL.md).

Đo đủ tám tổ hợp. Chọn tập từ hạng 2–32 của Q hoặc patch. Trong tập và ngoài tập, xếp độc lập theo Q hoặc patch. Đo [Shapley](PATCH_TEXT_FACTOR_PROTOCOL.md), lượng từ mới, thứ hạng gốc và mức tăng khi chỉ đổi thành viên. Kiểm theo nhóm lỗi FP và P376.

Ưu tiên yếu tố có đóng góp lớn nhất cả hai split nếu CI95 dương. Nếu riêng yếu tố đó không đủ +5, đánh giá tương tác trước khi đề xuất cách chọn. [Hậu kiểm](GOAL.md).
