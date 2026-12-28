# P465 · Độ sâu cần để chạm 80 khi biết đáp án

Đây là hậu kiểm có nhãn. Giữ DD, cho phép tăng riêng xác suất tên đúng thêm max(q) khi có lợi. Điểm là mAP giả định trên toàn bộ split với dot FP64 như P464ap, giữ nguyên các ca khác. Không dùng để báo cáo điểm phương pháp.

|Tập được phép sửa và phạm vi tìm tên|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Nhóm chính P464, DD top 128|76,947|75,476|
|Nhóm chính, DD top 512|77,995|76,688|
|Nhóm chính, hợp bốn top 512 của P376|79,016|77,955|
|Nhóm chính, cả từ điển|81,138|81,030|
|Mọi sketch đủ hai tên, DD top 32|77,624|75,573|
|Mọi sketch đủ hai tên, DD top 512|81,484|79,996|

Nhóm chính có 1.370 / 1.574 sketch. Top 1 sai, có hai tên để so, tên đúng thắng tên lớp photo sai nhưng nằm ngoài 32. Nếu chỉ sửa nhóm này, để chạm 80 cần tìm sâu tới hạng 5.050 / 12.254 của DD. Khi cho phép chọn các ca có lợi nhất ở mọi hạng, cần ít nhất 750 / 937 ca. Hai lần tính hạng theo P458 và P376 cho cùng kết luận. Đây là điều kiện trên đúng phép tăng một từ và nhóm đã chọn. Không suy rộng thành giới hạn của mọi cách đọc sketch. Chạy depth.py sau P464ap. [Kế hoạch](plan.md) · [Bảng](depth.csv) · [Ngưỡng](minimum.csv).
