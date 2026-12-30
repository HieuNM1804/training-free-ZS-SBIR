# P921 · Cùng một cặp photo có cần sửa theo hai chiều trái nhau?

[Thiết kế](plan.md) · [Chấm](p921.py) · [Tổng hợp](report.py) · [Bảng số](results.txt)

Chẩn đoán hậu kiểm trên điểm P914 ở Kaggle offline, 40 sketch mỗi lớp, 1.000 / 840 truy vấn, toàn bộ gallery. Với photo a đúng ở hạng r và b sai xếp trên a, cộng 1/(h r) vào W(a,b) nếu điểm b lớn hơn hẳn. h là số hit ở cutoff. Tách các cặp hòa và truy vấn trắng. Kiểm tra tổng khôi phục 1 − AP, AP đối chiếu KD P915.

Cần bù a nhiều hơn b để đảo hạng. Với lớp của b có thể cần bù ngược lại. Một độ bù cố định cho mỗi ảnh không thể đảo cả hai, tương tự cho hệ số nhân dương với điểm không âm. Cộng min(W(a,b),W(b,a)) mỗi cặp một lần, chia số truy vấn, nhân 100. Đây là khối lượng trọng số lỗi ban đầu theo điểm phần trăm. Sau can thiệp r và h có thể đổi nên không suy ra trần AP. Kết quả cũng không giới hạn thay đổi véc tơ độc lập từng photo nếu tác dụng còn phụ thuộc q.

|Chỉ số xung đột|Ext‑1 toàn bảng|Ext‑2 toàn bảng phụ|Ext‑2 @200|
|---|---:|---:|---:|
|P376|2,573 [2,135, 3,024]|3,367 [2,550, 4,237]|0,735 [0,364, 1,184]|
|Cosine N49/F49|1,929|2,934|1,614|
|Cosine posterior|2,159|2,925|1,205|

Bootstrap có điều kiện theo lớp, 10.000 lượt seed 42. Chia đôi khối lượng cặp cho hai đầu, giữ bảng xung đột cố định. Khoảng này mô tả biến thiên phần đóng góp theo lớp. Hai đầu không được tái ước lượng. Đạt tiêu chí trên toàn bảng. Với Ext‑2 @200, chỉ số nhỏ hơn hai đối chứng và có 39/840 truy vấn trắng. Không dùng lập luận toàn bảng để kết luận đây là nút thắt chính của @200.
