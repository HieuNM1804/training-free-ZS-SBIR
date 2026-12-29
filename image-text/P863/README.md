# P863 · Đọc đều vẫn chứa thông tin về lớp

[Thiết kế](plan.md) · [Kết quả](results.csv) · [Mã](p863.py)

Bác bỏ cách lấy trung bình 49 patch để ước lượng phần dịch chung. Hậu kiểm 1.176 / 1.132 sketch trong hai cặp đã chọn, 32.875 từ, đủ gallery. AP của năm cột kiểm tra trùng P862, sai lệch tối đa của điểm gốc so P376 dưới 0,00003 điểm. CI ghép theo nguồn, 10.000 lượt seed 42.

|Lớp|Đổi câu, Δ AP|Trừ dịch của đọc đều, Δ AP [CI 95%]|
|---|---:|---:|
|parrot|+2,930|+0,009 [−0,195, 0,227]|
|chicken|−0,626|−0,101 [−0,190, −0,032]|
|window|+3,567|+2,695 [2,148, 3,297]|
|door|−2,378|−1,104 [−1,450, −0,800]|

Ở cặp parrot và chicken, AUC của độ thay đổi logit khi đổi câu giảm từ 0,775 xuống 0,474 sau khi trừ tín hiệu đọc đều. AUC này chỉ đo thứ tự giữa các sketch của hai lớp. Đó không phải xác suất nhận dạng của CLIP. Ở cặp window và door, AUC 0,608 → 0,617. Tín hiệu khi bỏ chọn vị trí không phải chỉ là nhiễu chung. Không chuyển phép sửa này thành phương pháp. Chạy build.py, transfer.py abd630 p863 launch, fetch.py p863 rồi report.py.
