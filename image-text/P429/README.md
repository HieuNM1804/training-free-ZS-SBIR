# P429 · Bội số nội dung trước mã vị trí

Loại. Pilot 1.000 / 840 sketch, photo DD đầy đủ, β 90. Hiệu chỉnh attention cho nội dung bị lặp làm điểm kém đi. Cùng RGB, encoder và cách đọc. Chênh lệch ghép theo lớp 10.000 lần seed 42.

|Can thiệp|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Cả 12 block|74,625|71,735|
|Δ và CI 95%|−1,798 [−3,277, −0,499]|−2,774 [−4,265, −1,334]|
|Chỉ 1 đến 11|73,288|73,732|
|Chỉ block 12|76,196|73,201|
|Tráo vị trí|33,890|32,115|

Bội lớn nhất có khoảng 8–46 / 9–46 và trung vị 33 / 34 trên 49. Không có trường hợp không lặp trong mẫu, do đó không thể xác nhận đối chứng đó bằng ảnh thật. Nhánh không đổi của cùng worker lệch trung bình có dấu dưới 0,00002 điểm so với DD. Khi chỉ can thiệp block cuối, tổng attention trung bình đặt lên nội dung lặp giảm từ 30,19% / 31,81% xuống 1,68% / 1,82%. Tương tác giữa hai vị trí can thiệp trái dấu giữa hai split. Không có cơ sở xem lặp nội dung là nhiễu. Không thể suy ra patch lặp là nền trắng chỉ từ phép bằng nhau.

Chạy start429.py multi429a, measure.py rồi mechanism.py với cache P350 và P308, P351. [Kế hoạch](plan.md), [Điểm](scores.csv), [Cơ chế](mechanism.csv). Các số isolated_diff ở nhóm không lặp rỗng là giá trị khởi tạo của phép max, không phải quan sát.
