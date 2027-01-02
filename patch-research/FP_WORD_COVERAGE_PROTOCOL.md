# 64 từ có mang thông tin riêng của sketch?

Tách [92,79 / 93,14](PATCH_NAME_WEIGHT_RESULTS.md) thành chọn một từ bắt buộc, cho giữ P376 và bỏ ID tên thật trước khi lấy 64 từ. So cùng số từ đầu FP, Q, ô, sketch khác cùng hoặc khác lớp, danh sách đều. Chỉ dùng nhóm có ánh xạ khi bỏ tên. Đo thêm toàn tập trước khi bỏ.

**Hậu kiểm có nhãn** theo [phép chuyển](STABLE_TERMS_PROTOCOL.md). Chọn bằng AP trên A, chấm B rồi đảo vai. Giữ thứ tự đề cử khi hòa. Chỉ ưu tiên danh sách FP nếu bỏ tên và bắt chọn vẫn hơn P376, hơn danh sách khác lớp ít nhất 5 với CI95 dương trên hai split. [Điều kiện](GOAL.md).
