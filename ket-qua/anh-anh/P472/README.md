# P472 · Hiệu ứng khi ngắt đồng thời hai cập nhật ViT

**Loại tiêu chí độ bền.** Tính 22 can thiệp đơn và 231 cặp cho mỗi sketch ở 11 block trước bộ đọc DD. Các cặp dùng chung trạng thái trước điểm ngắt. Không biến đổi RGB. Số dưới đây là số tên đúng trong top 32 khi được xem tất cả kết quả, không phải hiệu quả của phép chọn không nhãn.

|Trên nhóm DD sau 512|Ext-1|Ext-2|
|---|---:|---:|
|Tổng đủ điều kiện|132|160|
|Có ít nhất một lần đơn|38|30|
|Có ít nhất một cặp thật|84|78|
|Có ít nhất một cặp tuyến tính|72|65|
|Cặp thật có, mọi lần đơn không có|48|48|
|Chỉ cặp thật, ngoài hợp đơn và tuyến tính|20|24|

Ghép cùng từ ở lớp khác, cùng hạng tốt nhất trong 22 lần đơn, DD ngoài 512. Chỉ ghép được 23/38 và 12/30. Lợi thế giữ hạng sau khi trừ đối chứng tuyến tính là +12,87 [3,82, 19,70] và −2,20 [−23,21, 12,82] điểm phần trăm. Ghép cùng sketch, 37/38 và 30/30, lợi thế tương ứng −4,55 [−10,05, 0,72] và −3,67 [−10,57, 2,26]. CI 95% ghép lớp đích, 10.000 lần seed 42. Nhiều cơ hội hơn làm tăng độ phủ. Chưa có bằng chứng tên mới dễ nhận biết từ độ bền. Hạng DD và hợp top 32 đơn khớp P351, sai khác lớn nhất của các tọa độ khi chạy gộp các lượt đơn dưới 3×10⁻⁶.

Dùng cache P469, P350, P351 và P308 trên Kaggle offline. Đặt PYTHONPATH đến .review, chạy `python -B start.py pairs472a`, `python -B monitor.py`, `python -B report.py`. [Độ phủ](coverage.csv) và [đối chứng](evidence.csv).
