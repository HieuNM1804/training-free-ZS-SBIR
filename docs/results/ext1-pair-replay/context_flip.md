# Đổi hướng và độ lớn tại cùng vị trí

[Kế hoạch](context_flip-plan.md) · [T4](../../../experiments/ext1_pair_replay/context_flip.py) · [Dữ liệu](context_flip.npz) · [CPU](../../../experiments/ext1_pair_replay/context_flip_report.py) · [Kết quả](context_flip.txt)

Sketchy Ext‑1 phát triển, T4, `research/local-head-crossover`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Dùng hai cách đọc M và U trong [đối chứng](crossover.md). 14.179 sketch trên đủ 17.100 photo.

| Hướng | Độ lớn | mAP | P@100 |
|---|---|---:|---:|
| U | U |68,304|76,467|
| U | M |68,327|76,407|
| M | U |69,168|76,962|
| M | M |69,159|76,854|

Trung bình hai thứ tự thay U sang M, thay hướng giúp 0,848 [0,394, 1,345], thay độ lớn 0,007 [−0,183, 0,223]. Dấu của AP riêng từng ô và tác động thay ô trong tổng ngược nhau ở 22,84% ô có nét khi lấy trung bình theo sketch. Khi giới hạn ở các ô đúng lớp và giữ nguyên cả hai từ dự đoán, tỷ lệ là 19,29% trên 12.728 sketch. Bỏ các trường hợp hòa khỏi mẫu số tỷ lệ. Nhãn chỉ phục vụ chẩn đoán. Chọn bằng AP với ngữ cảnh cho 70,813, hơn chọn AP từng ô 0,412 [0,356, 0,472]. Không qua ngưỡng. Xem [phân tích cộng tính](context_sum.md). Bootstrap 5.000 mẫu ghép theo 25 lớp, seed 42.
