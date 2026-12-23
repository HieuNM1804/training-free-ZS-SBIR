# Bằng chứng nhạy với một vị trí có giúp nhận dạng?

23/12/2026 · `research/single-address-evidence` từ `4922e206` · Ext‑1 phát triển, Kaggle 2 T4. [Thiết kế](role_minaddr-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_bminstream.py) · [CPU](../../../experiments/ext1_pair_replay/role_minstream_report.py) · [Bảng](role_minstream.txt).

**Loại.** Một lượt backbone trên ảnh gốc. So với giữ nguyên cả 49 vị trí, phương pháp lấy xác suất thấp nhất của từng tên khi bỏ đóng góp từng địa chỉ ở attention cuối, giữ khối lượng đọc patch rồi chuẩn hóa lại. Mỗi từ có thể đạt cực tiểu ở vị trí khác. Đối chứng giữ dãy xác suất mới nhưng sắp theo thứ tự tên cũ.

| Đầu đọc | Gốc | Cực tiểu | Đối chứng | Chênh mAP với gốc [CI95] | Lớp tăng |
|---|---:|---:|---:|---:|---:|
| B1 |68,803|67,649|68,396|−1,153 [−1,771, −0,640]|5/25|
| Z |75,101|73,664|74,751|−1,437 [−1,963, −1,001]|0/25|

Tại hạng 11–32, mức giảm log xác suất lớn nhất của tên lớp đúng so với trung bình hai từ liền kề cao hơn 0,090 [0,041, 0,148] nat ở B1 và 0,083 [0,049, 0,129] ở Z. Trong 1.819 sketch của Z thuộc 23 lớp này, mAP giảm 2,04 điểm. Chưa suy ra tên nhạy là tên đúng. Xét sau suy luận bằng ID từ và thứ hạng gốc. Khoảng tin cậy danh nghĩa ghép theo lớp 5.000 lần seed 42. Không dùng nhãn khi sửa biểu diễn.

Phép cập nhật giải tích khớp 3.528 kiểm tra mô phỏng. Lần đầu Z vượt VRAM. Lần chạy lại lưu các batch đã hoàn thành về RAM và đối chiếu AP, P@100 gốc từng truy vấn trên cả hai GPU. Hai lần chạy B1 khớp cả đầu ra và thống kê độ nhạy. Gallery 17.100 ảnh kể cả trùng, 14.179 truy vấn. Không dùng Ext‑2 hay TU.

## Khi giữ nguyên từ và thứ hạng

[So khớp hậu nghiệm](role_matchaddr.txt) · [Mã](../../../experiments/ext1_pair_replay/role_matchaddr_report.py). Tìm một sketch khác lớp có cùng từ ở cùng thứ hạng 11–32 và xác suất gần nhất. Cho phép dùng lại đối chứng. Trên Z chỉ 916/1.819 sketch có đối chứng, dùng 372 sketch khác nhau. Chênh tuyệt đối giữa độ nhạy của từ đúng và cùng từ ở sketch sai lớp là −0,014 nat theo trung bình truy vấn và +0,051 theo trung bình lớp. Độ nhạy so với hai từ kề là +0,072 ở nhóm đúng và −0,012 ở đối chứng. Hiệu +0,084 cùng chiều 16/21 lớp. Với B1, 731/754 sketch có đối chứng, hiệu tương ứng +0,036 ở 12/18 lớp. Khoảng cách log xác suất tuyệt đối trung vị là 0,263 nat cho Z và 0,018 cho B1. Không có bằng chứng chắc rằng độ nhạy tuyệt đối nhận diện được tên đúng trong Z. Việc tái sử dụng đối chứng và lệch độ tin cậy hạn chế diễn giải.
