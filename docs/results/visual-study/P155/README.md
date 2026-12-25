# P155 · Dấu hiệu về độ khó và lợi ích riêng của prefix

**Loại giả thuyết đặc hiệu.** Trên 625 cặp cùng nguồn của P154, mức đồng thuận dự báo AP cao ngay cả khi dùng query CLS động (NP). Nó không dự báo lợi ích dương của việc thay query phía sketch trong cả hai cách đọc photo.

|Đại lượng|Tương quan sau kiểm soát độ tập trung [CI95]|
|---|---|
|AP của NP|+0,349 [+0,240, +0,448]|
|Đổi sketch, photo dùng CLS động|−0,042 [−0,102, +0,018]|
|Đổi sketch, photo dùng prefix|−0,065 [−0,116, −0,010]|
|Đổi riêng sketch trừ đổi riêng photo|−0,026 [−0,088, +0,037]|
|Đổi cả hai so NP|−0,060 [−0,125, +0,002]|

Độ dễ chung và hiện tượng bão hòa AP đều phù hợp. Chưa chứng minh được nguyên nhân. Không dùng Z trong phương pháp. Kiểm tra tiếp ở value thay vì chọn patch. 10.000 bootstrap lớp, seed 42. Chạy check.py từ thư mục chứa ket-qua. Đã ghép lại hai phần P128 chẵn/lẻ, đối chiếu cả 5 cột AP qua ID của P109 và hai cột với P147/148 trên đủ 14.179 sketch, sai số dưới 10⁻⁶ trước khi chọn cặp. Lần kiểm tra đầu ghép nối tiếp bị chặn do sai thứ tự. [Kế hoạch](plan.md) · [Kết quả](decision.json) · [Cách đo](../P154/README.md).
