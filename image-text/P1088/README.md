# P1088 | Ghép vị trí của các head ở cả sketch và photo

**Loại.** Pilot trên research.ipynb với 300 / 252 sketch và toàn gallery. Mở rộng P497. Giữ kỳ vọng của từng head, thay đổi sự đồng xuất hiện tại một vị trí rồi giải mã qua MLP cuối. [Thiết kế](plan.md) · [Đối chứng](effects.csv) · [Kiểm tra](rank_audit.csv)

|Điều kiện|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|P376|75.185|80.057|
|DD|75.367|79.129|
|Both|73.348|78.879|
|PhotoOnly|74.271|79.684|
|SketchOnly|74.346|79.483|
|Independent|75.160|80.073|
|Shifted|74.646|79.871|

Both trừ Z theo hai split, CI 95% bootstrap 10.000 lượt theo lớp, seed 42. -0.090 [-2.710, 2.429] / +1.049 [-3.284, 4.498]

Both trừ P376 theo hai split, CI 95% bootstrap 10.000 lượt theo lớp, seed 42. -1.837 [-3.302, -0.584] / -1.178 [-4.639, 2.044]

Both trừ Independent theo hai split, CI 95% bootstrap 10.000 lượt theo lớp, seed 42. -1.812 [-3.244, -0.585] / -1.194 [-4.612, 1.976]

Both trừ Shifted theo hai split, CI 95% bootstrap 10.000 lượt theo lớp, seed 42. -1.298 [-2.195, -0.567] / -0.992 [-3.410, 1.066]

Không đạt ngưỡng ở cả hai tập. Không thể quy hiệu ứng này cho mọi cách đọc patch. Kiểm tra hoán vị có sai khác khi điểm gần bằng nhau. Chạy report.py ph1088a và rank_check.py.
