# P124 · Dịch chung có khiến ảnh sai vượt ảnh đúng?

**Bác giả thuyết dịch chung gây hại trên các cặp đang sai.** Thay query CLS tự nhiên bằng query cố định chỉ ở sketch làm tăng khoảng cách cosine có trọng số giữa ảnh đúng và ảnh sai trên các cặp NP xếp ngược. Thành phần chung giữa các lớp góp dương ở 20/25 lớp. Chưa thể kết luận nên loại bỏ biến thiên theo sketch. Phép đo dùng nhãn sau chấm và chưa phải phép can thiệp ở suy luận.

## Đối chiếu thứ hạng trên Ext‑1

NP và Qfix đọc 49 patch block 12. Photo giống nhau. 14.179 sketch đơn, 17.100 photo, Kaggle offline. NP được 63,739 mAP@all và 75,240 @200. Qfix được 66,870 và 76,639. Mức tăng @all là **3,131** [1,614, 4,842] điểm, 19/25 lớp tăng, bỏ lần lượt một lớp còn [2,615, 3,319]. 2.118.665.210 cặp sửa, 971.904.445 cặp hỏng. 246.667 lượt ảnh đúng vào và 190.928 lượt ra top 200. [Điểm P109](../P109/metrics.csv) · Đối chiếu (tệp cục bộ).

Mỗi cặp với một ảnh sai xếp trên ảnh đúng ở hạng r đóng góp 1/(Rr) vào 1−AP, với R là số ảnh đúng. Cộng riêng các cặp sửa theo hạng trước, cặp hỏng theo hạng sau, và hiệu hai trọng số với cặp vẫn sai. Bootstrap ghép 10.000 lượt theo lớp, seed 42, giữ trọng số từng sketch.

|Thành phần|ΔmAP [CI95]|
|---|---:|
|Cặp sửa|+9,636 [7,449, 12,121]|
|Cặp hỏng|−4,160 [−5,402, −3,074]|
|Trọng số cặp vẫn sai|−2,345 [−3,654, −1,199]|

Đây là đẳng thức kế toán AP. Một ảnh đúng đi lên làm 1/r tăng trên các cặp còn sai của ảnh đó. Số âm ở hàng cuối tự nó không chứng minh một lỗi mới.

## Can thiệp và phép đo

Với vector đơn vị a,b ở hai đầu, độ dài trước chuẩn hóa n,m và thay đổi thông điệp từng head d_h, ta có d = Σ d_h = (m+n)(b−a)/2 + (m−n)(a+b)/2. Chiếu d_h vuông góc với a+b rồi nhân 2/(n+m) cho u_h, tổng bằng b−a. Thống kê chính lấy t = Σ Proj_⊥a u_h. Phép kiểm tra độ nhạy lấy t = b−a. Đây là một quy ước phân bổ, không đo hiệu ứng xóa head. [Kế hoạch khóa](plan.md) và checksum (tệp cục bộ).

Mỗi sketch q có V(q) bằng tổng p⁺−p⁻ trên các cặp NP xếp sai, cân theo 1/(Rr). Với lớp c, D = E[V·t | c]. S bằng tích vô hướng của V trung bình ở c với t trung bình đều ở 24 lớp còn lại. C bằng tích hai trung bình của chính lớp c trừ S. I = D−S−C đo hiệp biến trong lớp. Đây là biên cosine có trọng số, không quy đổi ra mAP. Nhãn và tham chiếu nhiều sketch chỉ xuất hiện sau chấm. Trung bình đều theo lớp, bootstrap giữ tham chiếu cố định.

|Biên × 1.000 trên cặp sai NP|Ước lượng [CI95]|Số lớp dương|
|---|---:|---:|
|D tổng|5,091 [2,710, 7,942]|22|
|S chung giữa lớp|2,490 [1,612, 3,355]|20|
|C theo lớp|7,633 [4,940, 10,821]|24|
|I trong lớp|−5,032 [−6,203, −3,975]|0|

S trên cặp hỏng là −0,437 [−0,652, −0,258] nhưng trên toàn bộ cặp sai ban đầu lại dương ở cả hai nửa. Bác H theo [tiêu chí đã khóa](decision.json). Không loại bỏ hướng chung dựa vào chỉ số lặp ảnh sai.

## Độ bền và giới hạn

Đổi chéo hai nửa (tệp cục bộ) để tính hướng tham chiếu trên sketch khác cho I = −5,039 [−6,212, −3,981]. Cân đối hai đầu (tệp cục bộ) lấy trung bình hai bộ trọng số trên cặp vẫn sai cho I = −5,326 với tiếp tuyến và −3,435 với dây cung, cả hai âm ở 25/25 lớp. Bản `symmetric_posthoc.json` bị đảo hai nhãn crossed và persistent, chỉ dùng bản checked đã đối chiếu tổng từng lớp. Dấu âm có thể do cách chọn cặp hoặc hình học chuẩn hóa. Bước tiếp theo dùng các cặp xác định trước, độc lập với cả hai đầu, và kiểm tra riêng chênh lệch giữa lớp với độ phân tán trong lớp. Các phân tích hậu kiểm này chưa chứng minh nguyên nhân.

## Tái lập

Nhánh `research/visual-secant` ở `abb8a7cb`, thư mục `experiments/visual_secant`. Dùng `start.py` và `fetch.py` cho phiên P109 đã giữ nguyên với hai GPU, `observe.py` chỉ đo sau xếp hạng. GPU 0 (tệp cục bộ) và GPU 1 (tệp cục bộ) mất 532 và 521 giây. Cosine khớp tuyệt đối, sai số tổng vector dưới 3,2×10⁻⁷. Qua kiểm tra checksum, thứ hạng và số lượt. Để xác minh bản đã lưu, từ workspace chạy lần lượt `check.py`, `ap.py`, `cross.py`, `sym_checked.py`. Đối chiếu khóa (tệp cục bộ) và nhật ký (tệp cục bộ). Không mở lại Ext‑2 hoặc TU để thiết kế.
