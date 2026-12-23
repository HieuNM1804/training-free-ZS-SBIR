# Giới hạn của đối sánh bằng tên trùng

23/12/2026 · `research/source-excluded-kernel` trên `4922e206` · Ext‑1 phát triển, giữ mọi bản trùng. [Đề cương](role_tiecap-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_tiecap_report.py) · [Số](role_tiecap.txt) · [Cận đóng góp](role_disjoint.md).

Xét lớp điểm mà tất cả photo không giao tên trong k tên đầu với sketch đều hòa nhau, phá hòa ngẫu nhiên đều. Ưu ái tối đa cho lớp này bằng cách cho biết mọi nhãn trong phần có giao. Đưa các ảnh đúng có giao lên đầu, các ảnh sai có giao xuống cuối. Các phép đổi chỗ này không giảm AP vì mỗi ảnh đúng chỉ dịch lên hoặc giữ hạng. Đây là cận cho kỳ vọng AP dưới giả thiết hòa nêu trên.

Đặt p là số ảnh đúng đứng trước khối hòa, m là số ảnh trong khối, t là số đúng trong khối. Tại hạng p+i trong khối, xác suất dương là t/m. Khi biết ảnh đó dương, số dương trước nó trong khối có kỳ vọng (i−1)(t−1)/(m−1) với m>1. Tổng precision kỳ vọng trên các vị trí dương trong khối cộng p, chia cho p+t cho cận. Kiểm tra bằng duyệt mọi cách đặt ảnh đúng trong khối đến 9 photo. Đếm mỗi photo đúng một lần theo ID hàng kể cả khi trùng cả hai tên.

| Hệ | k | Gốc | Cận | Gốc trừ cận [95%] |
|---|---:|---:|---:|---:|
| B1 |1|68,80|34,58|34,22 [27,29, 41,48]|
| B1 |2|68,80|54,99|13,81 [9,27, 18,68]|
| W₀ |1|74,59|38,03|36,55 [30,56, 42,81]|
| Z |1|75,10|16,73|58,37 [52,08, 64,14]|
| Z |2|75,10|26,73|48,37 [42,54, 54,07]|

Bootstrap ghép theo 25 lớp, 5.000 lần seed 42. Loại cách chỉ so khớp cứng k tên đã thử. Không áp dụng cho phép so tên khác nhau, toàn phân bố, điểm ảnh liên tục hoặc phá hòa có thông tin. Không suy ra nguyên nhân bên trong CLIP.
