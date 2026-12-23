# Khoảng cách tâm và thiên lệch của ứng viên ở hai đầu đọc

[Thiết kế](native_shift-plan.md) · [GPU](../../../experiments/ext1_pair_replay/native_shift.py) · [CPU](../../../experiments/ext1_pair_replay/native_shift_report.py) · [Dữ liệu](native_shift.npz) · [Kết quả](native_shift.txt)

Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo giữ nguyên, 25 lớp. ViT‑B/32 đóng băng, Kaggle T4, `research/sketch-ink-intercept` từ `e04f01ef40504c31c564b8cfdf6853175ac83488`. Cùng preprocessing, checkpoint và evaluator, tái tạo fixed-prefix sai khác tối đa 0. Mọi phép trừ tâm ở đây đều dùng nhiều ảnh, chỉ để chẩn đoán. S và P cân bằng theo nguồn và lớp, bỏ toàn bộ nguồn query. LOO dùng các sketch khác, bỏ đúng truy vấn, không cân bằng hay dùng lớp. LOO vẫn bao gồm các bản vẽ khác cùng nguồn.

| Đầu đọc | Khoảng cách tâm S, P | Gốc | q−S | q−S+P | LOO |
|---|---:|---:|---:|---:|---:|
| CLS nguyên bản |0,514|30,161|65,355|44,709|65,363|
| Fixed-prefix |0,304|69,159|73,218|71,195|73,247|

Bốn cột cuối là mAP. Trước L2, với q đã chuẩn hóa và hai photo đơn vị p,n, thêm P vào q−S đổi biên đúng sai đúng bằng Pᵀ(p−n). Chuẩn hóa query nhân mọi điểm với cùng hệ số dương. Cộng lại P có thể đẩy một ứng viên lên cho nhiều truy vấn cùng lúc. Chuyển tâm ở đây là phép dịch trước L2. Không khẳng định hai phân bố sau chuẩn hóa trùng nhau.

Với CLS, trừ S thắng gốc 35,194 [29,882, 40,795], thắng đưa tâm về P 20,646 [15,926, 25,642]. Với fixed-prefix, hai số là 4,059 [2,350, 5,718] và 2,022 [0,529, 3,456]. Khi loại S ở cả hai, lợi thế của fixed-prefix giảm từ 38,998 còn 7,863. Chênh của chênh là 31,135 [26,544, 35,901]. Đây là tương tác, không phải phân rã nhân quả theo layer. LOO so với trừ S chênh 0,008 và 0,029, cả hai CI chứa 0. Bootstrap có điều kiện theo lớp truy vấn, 5.000 lần seed 42, giữ tham chiếu cố định. Chưa chứng minh chuyển sang tập độc lập.
