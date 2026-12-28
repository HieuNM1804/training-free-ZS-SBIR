# P441 · Mức biến thiên còn trong không gian hàng của conv1

Đo trên cả 14.179 / 12.694 sketch gốc, không đưa ảnh thay thế vào CLIP. Ma trận 768 × 3.072 có hạng 768, sai số trực chuẩn tối đa dưới 3e−15. R là tỷ lệ tổng bình phương khoảng cách giữa các patch còn lại khi chiếu trực giao lên không gian hàng của conv1. Đây là mức có thể khôi phục về mặt tuyến tính, không phải năng lượng của đầu ra thô hay tỷ lệ ngữ nghĩa còn lại.

|Quan sát|Ext-1|Ext-2|
|---|---:|---:|
|Trung vị R|95,587%|95,645%|
|Trung vị trên đối chứng tráo tọa độ|35,102%|35,336%|
|AP khi R cao nhất trừ thấp nhất cùng nguồn|−2,725|−3,200|
|Cùng nguồn và cùng số vị trí riêng, CI 95%|+0,013 [−2,258, 2,316]|−1,623 [−3,295, 0,137]|
|Số nguồn có cặp ở hàng trên|1.390|1.302|

Không đạt ngưỡng theo đuổi. Một số chi tiết có thể rất ít năng lượng nhưng quan trọng cho phân biệt đối tượng. Không kết luận đã loại trừ mọi mất mát trong conv1. Đối chứng hoán vị hàng cơ sở dùng một hoán vị seed 42. Bootstrap ghép lớp 10.000 lần. Dùng nhãn và liên kết nguồn trong hậu kiểm DD P376. Chạy start441.py null441a, fetch.py và report.py sau P291, P376 và P431. [Phép đo](geometry.csv), [kiểm tra](checks.json), [kế hoạch](plan.md).
