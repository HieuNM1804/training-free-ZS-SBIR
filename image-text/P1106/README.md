# P1106 | Đúng photo có cần thiết khi đọc sketch?

**Loại giả thuyết đã khóa.** Đối chứng có nhãn sau khi khóa điểm P1104. Giữ photo được chấm, chỉ thay query của photo dùng để đọc sketch. Tráo song ánh trong lớp hoặc qua lớp, giữ mọi bản trùng. Các đối chứng này không hợp lệ để suy luận.

| Chỉ số trên mẫu 300 / 252 sketch | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| P376 |75,185|80,057|
| P1104 |75,175|79,226|
| P1104 trừ tráo trong lớp |+0,195 [0,105, 0,294]|+0,293 [−0,059, 0,755]|
| P1104 trừ tráo khác lớp |+0,136 [−0,620, 0,816]|−0,486 [−2,158, 0,941]|
| Độ lệch AP tuyệt đối khi tráo khác lớp |1,456|2,751|

Tái lập hai hàng gốc với sai số bằng 0. Tính trung bình AP của ba phép hoán vị seed 42–44 trước khi bootstrap theo lớp 10.000 lần seed 42. CI có điều kiện trên ba hoán vị. Chênh với tráo vị trí của P1104 chưa chứng minh query riêng mang lại lợi thế. Tỷ lệ tăng điểm cặp trong CSV không phải tỷ lệ đảo thứ hạng. Chạy audit.py cùng hai zip P1104. Chạy lại qua research.ipynb cần kết quả P1104 trong ph1104a, bridge.py launch ph1106a rồi monitor.py.
