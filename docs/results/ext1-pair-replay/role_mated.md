# Giữ vật thể khi đổi miền của ứng viên

22/12/2026 · [Kế hoạch](role_mated-plan.md) · [B1](../../../experiments/ext1_pair_replay/role_bmated.py) · [Z](../../../experiments/ext1_pair_replay/role_nmated.py) · [CPU](../../../experiments/ext1_pair_replay/role_mated_report.py) · [Số liệu](role_mated.txt).

14.179 sketch, mỗi lần 99 vật thể đúng lớp và 2.400 sai lớp, loại nguồn của chính truy vấn khỏi đối chiếu, seed 42. Đọc mỗi vật thể qua một bản vẽ chọn ngẫu nhiên hoặc photo nguồn tương ứng. Đó là phân tích phụ trên Ext‑1. Gallery chính còn đủ 17.100 ảnh. Hai GPU khớp mọi phép so CLS. Đơn vị là AP trung bình nhân 100.

| Đầu đọc | Sketch | Photo | Nhóm khó sketch | Nhóm khó photo |
|---|---:|---:|---:|---:|
| CLS sau MLP 11 |44,51|15,48|22,96|8,39|
| CLS sau attention 12 |63,97|45,11|32,56|17,79|
| CLS sau MLP 12 |60,48|38,60|29,30|13,95|
| B1 |67,45|71,59|34,01|31,06|
| Z |67,08|77,61|36,47|38,82|

Nhóm khó là 25% cuối trong lớp của Z khi đo B1 và CLS, của B1 khi đo Z. Chênh sketch trừ photo ở nhóm khó so với phần còn lại là +9,44 [5,58, 13,01] ở B1 và +10,90 [7,59, 14,48] ở Z. Với CLS cuối, chênh tương tác tương ứng −8,72 và −7,95. Nhóm khó vẫn yếu khi so với sketch. Việc lấy AP photo của hệ khác để chọn nhóm có thể gây thiên lệch. MLP cuối làm giảm AP qua CLS ở cả hai miền. Chưa suy ra tác động lên B1 và Z từ phép đo này.
