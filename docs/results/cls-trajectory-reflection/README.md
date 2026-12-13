# Chọn trục phản chiếu từ quỹ đạo CLS

Trong cùng ràng buộc giữ hai phép đọc LayerNorm của block cuối, thay trục phản chiếu bằng CLS sau block 3, 6, 9, 10 hoặc 11. Mỗi biến thể chỉ lấy một trạng thái trên mỗi ảnh. Trục mặc định dùng CLS sau khi cộng self-attention vào chính CLS và bias của block cuối. B1 vẫn dùng 601 từ, β = 10 cho phân bố từ và β = 30 cho vector text.

Pilot xét 15 cấu hình, thay riêng sketch, riêng photo hoặc cả hai. Mỗi lớp lấy 32 sketch và chấm đủ gallery. Với trọng số hai split bằng nhau, cấu hình tốt nhất dùng block 9 cho photo và trục mặc định cho sketch. Trung bình mAP tăng 0,109 điểm ở pilot và 0,025 khi chấm đầy đủ. Khóa `b33802151d60105354aae56dae190e83279b7520` trước khi đo TU-Berlin. Các thí nghiệm trước đã có điểm TU nên đây là phép kiểm tra chuyển bộ lặp lại. [Pilot và quy tắc chọn](results/plan.json) · [Quyết định](results/decision.json)

| Phép đo | Mặc định | Block 9 cho photo | Thay đổi mAP, khoảng 95% theo lớp |
|---|---:|---:|---:|
| Ext-1 mAP@all / P@100 | 76,104 / 80,029 | 76,164 / 80,239 | +0,061 [−0,186, +0,332] |
| Ext-2 mAP@200 / P@200 | 75,256 / 73,295 | 75,246 / 73,233 | −0,010 [−0,456, +0,328] |
| TU-Berlin mAP@all / P@100 | 74,437 / 78,395 | 74,425 / 78,399 | −0,011 [−0,297, +0,262] |

Hai T4, CLIP ViT-B/32 đóng băng, một ảnh gốc, bộ 4.096 photo seen cố định, seed 42. Dùng evaluator KD-SBIR cho từng truy vấn. Điểm từng truy vấn của đối chứng khớp tuyệt đối với lượt đo trước trên cả ba tập. Các khoảng bootstrap đều gồm 0. Hiện chưa có bằng chứng cho lợi ích ổn định của việc đổi block. [Ext-1](results/canonical-sketchy_1.json) · [Ext-2](results/canonical-sketchy_2.json) · [TU](results/canonical-tuberlin.json) · [Mã](../../../experiments/cls_trajectory_reflection/study.py)
