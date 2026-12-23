# Tín hiệu ở hai tên đầu không đủ để sửa AP bằng cách san bằng chúng

18/12/2026 · research/naming-route-decomposition tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Ext‑1 phát triển. [Kế hoạch](route_reversal-plan.md) · [GPU](../../../experiments/ext1_pair_replay/route_reversal.py) · [Số liệu theo lớp](route_reversal.npz) · [Báo cáo CPU](../../../experiments/ext1_pair_replay/route_reversal_report.py) · [Bảng](route_reversal.txt) · [Kiểm tra độc lập](../../../experiments/ext1_pair_replay/check_route.py)

[Phép đo nội suy](route_transfer.md) không đo tên đứng đầu. Ở đây a và b là hai tên đứng đầu **riêng từng ảnh** theo CLS gốc. Trên các ảnh mà câu truy vấn cố định F đổi lựa chọn từ a sang b trong phép so giữa hai từ, Y đo độ chênh logit a trừ b ở miền kia khi lấy trung bình trên cùng lớp khác nguồn trừ trung bình khác lớp. Y âm cho thấy b có tương phản lớp mạnh hơn. Y không phải nhãn từ đúng do con người cung cấp hay điểm truy hồi.

| Cách chọn a, b | Miền đầu vào | Tỷ lệ F đảo thứ tự | Y khi đảo và CI95 | Tỷ lệ Y âm khi đảo |
|---|---|---:|---:|---:|
| Hợp từ, logit gốc | Sketch |35,28%|−1,083 [−1,300, −0,875]|68,54%|
| Hợp từ, logit gốc | Photo |31,75%|−1,255 [−1,656, −0,902]|70,16%|
| Thứ tự tọa độ z | Sketch |28,08%|−0,860 [−1,269, −0,417]|64,47%|
| Thứ tự tọa độ z | Photo |24,55%|−0,765 [−1,071, −0,472]|58,98%|

Trên hợp từ, khi chỉ xét phần chọn vị trí F trừ U, Y trung bình vẫn âm ở sketch −0,924 và photo −1,039. Tuy nhiên các đầu đọc khác cũng thường cho Y âm. Các tập bị đảo có thành phần khác nhau nên so độ lớn tức thời chưa chứng minh riêng F vượt N. Khi ghép cùng lớp và cặp a, b trên z, chênh Y theo F ở sketch chỉ +0,000096 [−0,000253, 0,000348]. Do đã cố định lớp và tên, Y khác nhau gần như chỉ qua phần loại nguồn. Trong 343 đối chiếu cùng nguồn, khoảng cách logit của hai tên vẫn lệch trung bình 0,645. Chênh hiệu ứng bỏ từ đầu +0,117 [−1,790, 0,942] điểm AP không tách khỏi 0.

## Kiểm tra tác động xếp hạng

Giữ nguyên mọi photo, thay riêng hai tọa độ z đứng đầu của sketch. Đo trên 14.179 truy vấn, 17.100 photo, đủ bản sao. Cột phải quy về toàn tập dù chỉ thay khi F bất đồng. Không dùng kết quả chọn theo nhãn khi suy luận.

| Phép thử | Mọi sketch | Chỉ khi F bất đồng |
|---|---:|---:|
| Hai tọa độ cùng bằng trung bình |−0,105|+0,028 [−0,002, 0,058]|
| Đổi hai tọa độ |−1,364|−0,023 [−0,114, 0,049]|
| Trừ tọa độ đầu |−11,768|−0,632 [−1,012, −0,301]|
| Trừ tọa độ thứ hai |−2,817|−1,897 [−2,695, −1,202]|

**Ngay cả khi biết trước truy vấn nào sẽ tăng AP, cách thay bằng trung bình có trần +0,306 [0,218, 0,425] mAP.** Loại hướng san bằng hai từ. Cận khi cho phép chọn tốt nhất giữa cả bốn thao tác cùng lựa chọn giữ nguyên là +1,791 [1,349, 2,349]. Điều này không chứng minh có thể đạt ngưỡng bằng một thuật toán hợp lệ. [Kết quả khác khi chọn tên theo tích với ảnh nguồn](redraw_name.md) do cách chọn hai tọa độ khác nhau.

Điểm gốc double là 78,013826, lệch +0,000053 mAP so với evaluator, trùng [bảng phân rã AP](event_cross.md) theo tổng mỗi lớp. Kiểm tra 600 AP bằng tính lại trực tiếp, 300 bài toán ghép và 200 phép trừ nguồn. Lần đầu bị gián đoạn lúc đọc ảnh, lần thứ hai dừng do nhầm trục ảnh với từ. Sau sửa, chạy lại toàn bộ và xác minh checksum của các tổng theo lớp. Bootstrap 5.000 mẫu seed 42 theo cụm lớp, cố định gallery và các mục tiêu ở miền kia. Không dùng ảnh biến đổi hay thay đổi CLIP ở tầng đầu vào.
