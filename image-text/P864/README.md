# P864 · Thứ tự hai từ và tín hiệu của từ yếu hơn

[Thiết kế](plan.md) · [Bảng và CI](results.csv) · [Mã](p864.py) · [Kiểm tra](manifest.json)

Loại. So với P376 trên mẫu 40 sketch mỗi lớp P630, đủ gallery chuẩn. Tất cả dùng 32.875 token, β 90. Hai đối chứng gốc khớp tuyệt đối theo từng truy vấn. Sai lệch lớn nhất của AP so với KD ở hai truy vấn kiểm tra mỗi split dưới 2×10⁻⁷. Bootstrap ghép lớp 10.000 seed 42. Không đọc thống kê tham chiếu.

|Thử nghiệm|Ext‑1 @all, 1.000|Ext‑2 @200, 840|
|---|---:|---:|
|DD|76,423|74,508|
|P376|76,238|74,810|
|Chênh lệch có dấu|73,403|73,986|
|Chỉ phần dương|76,024|74,036|
|Phân phối bên thắng|76,403|74,620|
|Phân phối bên thua|73,190|73,680|
|Đổi chỗ hai từ đầu|75,711|74,241|
|San đều hai từ đầu|76,107|74,588|

Chênh lệch có dấu so P376 là −2,835 [−6,491, −0,551] và −0,824 [−1,577, −0,055]. Trừ tín hiệu của các từ yếu hơn có hại. Đảo từ đầu với từ thứ hai so với san đều giảm thêm 0,396 / 0,347 điểm. CI chỉ loại 0 trên Ext‑1. Hai can thiệp này giữ tập ứng viên và tổng khối lượng, nên không cho biết tiềm năng khi bổ sung từ đúng đang vắng mặt. Không chọn hệ số sau thử.
