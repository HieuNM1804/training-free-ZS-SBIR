# P1083 | Ép query cho cùng logit trên các patch giống nhau trước mã vị trí

**Loại.** Pilot research.ipynb, 300 / 252 sketch, toàn gallery. [Giả thuyết](plan.md), [code](image/experiments/one_sketch/paths.py), [điểm](scores.csv), [CI](effects.csv).

|Điều kiện|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|P376|75,18|80,06|
|DD|75,37|79,13|
|Chỉ cân bằng logit trong nhóm|75,10|79,71|
|Chiếu query|69,46|76,52|
|Đổi hướng cùng góc và chuẩn|70,67|77,92|
|Chỉ thay logit ngoài nhóm|74,08|79,23|
|Khôi phục chuẩn query|69,84|76,80|

So với P376 giảm 5,73 điểm [−9,31, −2,53] / 3,54 [−7,53, +0,64]. So với đổi hướng cùng góc và chuẩn giảm 1,22 [−2,03, −0,55] / 1,40 [−2,17, −0,67]. Chiếu query thay đổi cả mức logit chung của nhóm và cách đọc các vị trí khác. Không suy ra nhóm này là nền. 25 hàng gốc khớp V114. Trong kiểm tra đổi thứ tự photo, có khác biệt xếp hạng khi điểm gần hòa, độ lệch score tối đa 1,87e−9 ở các hàng khác và metric tối đa 0,034 điểm phần trăm. Xem rank_audit.csv.
