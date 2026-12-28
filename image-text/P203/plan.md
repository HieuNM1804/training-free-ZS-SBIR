# P203 · Tách bias attention khỏi bias cuối và thứ tự khỏi độ phân tán

Khóa lúc 2026-12-26T06:40:22.186051 trước chấm trên Sketchy Ext‑1. Cùng ViT-B/32, 32.875 token, một cosine, seed 42. P202 bác bỏ vai trò chi phối của CLS. Chỉ bật nhóm bias trên sketch FP làm R giảm 8,909 mAP và U giảm 1,346. Giữ photo RFP, bỏ residual và MLP để thử đường trực tiếp. Đặt G = mAP(U) − mAP(R), với R là căn xác suất và U là xác suất chuẩn hóa L2. Kiểm tra hai câu riêng.

1. A bật các bias V và đầu ra attention, L bật dịch LayerNorm cuối. Dự đoán L đóng góp quá nửa mức tăng G theo Shapley hai thành phần. Cần cận dưới CI95 ghép lớp của G(L) − G(A) dương, cả hai hiệu ứng biên L dương và G(L) > G(A) ở ít nhất 17 lớp.
2. Perm nhận thứ tự logit AL nhưng giữ dãy giá trị đã sắp của FP. Spread nhận thứ tự FP và dãy giá trị AL. Dự đoán ảnh hưởng tới G đến chủ yếu từ dãy giá trị. Cần G(Spread) − G(Perm) có cận dưới dương, tăng ở ít nhất 17 lớp, dấu dương ở hai hiệu ứng biên, số ảnh đúng trong top 200 và sửa lỗi chung sâu. Trượt thì bác bỏ. Khi hòa dùng sắp ổn định theo thứ tự token. Hai phép thế phân vị chỉ dùng chẩn đoán. Không diễn giải việc đổi dãy giá trị thành chỉ đổi hệ số nhiệt độ.

Đo trực tiếp Best202 so Best201, FP, RFP, Psham và VisualCross có đúng hai đường hình ảnh của Best202 trước thông tin chữ. Mọi ảnh chuẩn giữ nguyên. Chỉ thăm dò Ext‑1. Không chọn phương pháp theo bảng này.
