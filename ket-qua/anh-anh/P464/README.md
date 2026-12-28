# P464 · Giới hạn của việc sửa thứ tự giữa hai tên

Chỉ chẩn đoán sau khi chấm DD. Trong 2.903 / 3.128 sketch có top 1 sai và đủ tên, 1.370 / 1.574 sketch xếp tên đúng a cao hơn tên c của photo sai đầu tiên nhưng a ở ngoài 32. Cùng một photo sai còn vượt mọi photo đúng với mọi cách chia lại tổng xác suất hai tên ở 1.346 / 1.560 trường hợp.

|Đại lượng trên nhóm này|Ext-1|Ext-2|
|---|---:|---:|
|Không thể sửa top 1 chỉ bằng chia lại giữa a và c|98,25% [97,32, 98,96]|99,11% [98,53, 99,56]|
|Còn bị chặn khi chia lại giữa tất cả tên lớp hiện diện|89,49%|95,62%|
|Trung vị ngưỡng bổ sung chia cho tổng xác suất hai tên|12,36 lần|21,94 lần|
|Trung vị tỷ trọng mới ở ngưỡng|0,293%|0,418%|
|Cộng max(q) vào tên thật, top 1 đúng nghiêm ngặt|1.257 / 1.370|1.530 / 1.574|

Với mỗi photo đúng, hiệu điểm của nó với photo sai là hàm tuyến tính của vector xác suất. Nếu hiệu luôn âm ở cả hai đầu mút, nó âm trên toàn đoạn. Tương tự với mọi đỉnh khi chia lại tổng trên nhiều tên. Cận chỉ áp dụng khi giữ nguyên các tọa độ còn lại. Đo trên dot thực, không khẳng định cận sau lượng tử hóa hoặc cận mAP.

Đối chứng cộng thêm δ vào a rồi chia cho 1+δ. Ngưỡng cần để vượt riêng photo sai đầu tiên là tỷ lệ trong [thiết kế](mass-plan.md), chưa đủ đảm bảo vượt mọi đối thủ. Biết tên thật là oracle. Dòng transfer_first trong [bảng ngưỡng](thresholds.csv) thay cách tính ngưỡng, cột strict vẫn là đối chứng cộng max(q) từ DD gốc. Không có hòa tại dung sai 1e−12. FP64 khớp toàn bộ đối thủ P462, sai số tính trực tiếp hai đỉnh dưới 4e−15. Bootstrap 10.000 lần theo lớp, seed 42.

Sau P462 chạy launch.py, fetch.py, report.py, launch_mass.py, fetch_mass.py, thresholds.py. [Kế hoạch](plan.md) · [Cận](bounds.csv) · [Kiểm tra](checks.csv).
