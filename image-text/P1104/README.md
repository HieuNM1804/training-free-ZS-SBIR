# P1104 | Photo tự chọn vùng trên sketch

**Loại.** Query của CLS photo ở attention cuối đọc 49 key và value của sketch. Giữ nguyên nhánh photo F49 và beta 90. Một sketch, toàn gallery, hai tập phát triển trên research.ipynb. Không có chọn lọc ảnh theo điểm.

|Cách đọc|Ext-1 @all, 300|Ext-2 @200, 252|
|---|---:|---:|
|P376|75,185|80,057|
|DD|75,367|79,130|
|P1104|75,175|79,226|
|Tráo vị trí|71,304|77,242|
|Đảo dấu logit attention|58,902|65,844|
|Cosine trực tiếp với query photo|51,850|60,558|
|Cosine trực tiếp với query sketch|54,811|63,257|

Chênh với P376 là −0,010 [−0,759, 0,663] / −0,831 [−2,203, 0,682]. Chênh với tráo vị trí là +3,872 [1,747, 6,097] / +1,985 [−2,500, 5,649]. Hoán vị làm mất liên hệ key–value. Để kết luận về tác dụng của danh tính photo cần đối chứng khác. Bootstrap lớp 10.000 lượt seed 42. Đổi thứ tự photo làm dao động metric tối đa 0,034 điểm ở kiểm tra gần hòa. Chạy report.py ph1104a và rank_check.py như P1083.
