# Cùng vị trí, thay cách đọc các head

[Kế hoạch](crossover-plan.md) · [T4](../../../experiments/ext1_pair_replay/crossover.py) · [Dữ liệu](crossover.npz) · [CPU](../../../experiments/ext1_pair_replay/crossover_report.py) · [Thống kê](crossover.txt)

Sketchy Ext‑1 phát triển, Kaggle T4, `research/local-head-crossover`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. So M dùng attention gốc của từng head với U dùng cùng trọng số trung bình head trong từng ô. Đầu đọc photo F không đổi. Khi đọc riêng từng ô có nét, AP của M kém U 1,463 điểm [−1,872, −1,063], trung bình ô trong mỗi sketch rồi trung bình sketch. Khi gộp thành vector duy nhất, U đạt 68,304 mAP và 76,467 P@100, kém F 0,855 [0,285, 1,483]. Loại U. Chọn theo nhãn giữa hai hướng cho từng ô, giữ độ lớn M, đạt 70,401. Không xem phép chọn này là cận trên.

| Phiếu ảnh theo lớp U → M | Số ô có nét | AP riêng U | AP riêng M | Giữ từ đầu prompt sketch |
|---|---:|---:|---:|---:|
| Đúng → sai |9.279|33,55|20,89|55,63%|
| Sai → đúng |3.995|22,32|28,69|59,87%|
| Đúng → đúng |118.750|77,66|75,85|79,29%|
| Sai → sai |113.497|9,77|9,21|57,35%|

Bảng lấy trung bình theo ô. Lớp là kết quả so với tâm photo trừ ảnh nguồn, chỉ dùng phân tích. 601 từ Open Images chỉ là đầu dò. Mất AP cục bộ có trọng số attention do nhóm vẫn đúng là 0,815 trên tổng 1,314 điểm thiệt hại gộp trước bù trừ. Chi phí này khác mAP toàn ảnh. [Thay riêng hướng và độ lớn](context_flip.md) kiểm tra nguồn gốc đổi chiều. CI ghép theo 25 lớp, 5.000 lần seed 42, giữ đủ ảnh trùng.
