# P488 · Dùng 48 vị trí khác để phân bổ trọng số cho patch

**Loại.** Mẫu P350, seed 42, 40 sketch mỗi lớp, gallery DD đầy đủ. Giữ cùng bộ trọng số attention cho từng head, thay thứ tự theo dự đoán của các patch còn lại. Xem [công thức](plan.md).

|Đo trên mẫu|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Giữ tự đóng góp|76,084|73,313|
|Bỏ tự đóng góp|75,286|72,695|
|Δ so với DD, CI 95%|−1,137 [−1,952, −0,282]|−1,813 [−2,970, −0,644]|
|Δ ở ca giữ trạng thái trúng 32, quy về toàn mẫu|−0,816|−1,479|

Bootstrap 10.000 lượt ghép lớp. Sai số 0 khi kiểm tra bộ trọng số và đối chứng xếp theo logit ban đầu. DD khớp từng AP. Không có tên nào từ sau 512 vào 32. Hậu kiểm phân tầng theo trạng thái sau can thiệp chưa định vị được nguyên nhân. Từ P469, chạy algebra.py, start.py hold488a, fetch.py, report.py và breakdown.py. [Kết quả](scores.csv) và [phân tầng](breakdown.csv).
