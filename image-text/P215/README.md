# P215 · Ưu tiên photo theo trục đều lặp lại giữa các bản vẽ

Dùng một sketch đầu tiên theo tên ở mỗi trong 2.499 nguồn có ít nhất hai bản vẽ. Chỉ trong evaluator, ước lượng dấu ưu tiên ảnh nguồn trên trục đều so với trung bình các ảnh cùng lớp. Kiểm tra trên 11.679 sketch còn lại bằng tỷ lệ thắng các photo cùng lớp. Tính đều nguồn trong lớp rồi đều 25 lớp. Không dùng liên kết nguồn hoặc nhãn khi truy hồi.

| Phép đo thay đổi tỷ lệ thắng nhân dấu | Điểm % [CI95] | Phần vượt kỳ vọng hoán vị dấu trong lớp |
|---|---:|---:|
|Best202 trừ Center|3,36 [2,52 đến 4,45]|3,06 [2,39 đến 3,83]|
|SwapQ trừ CenterQ|22,37 [20,10 đến 24,72]|21,14 [19,24 đến 23,13]|

Cả hai hiệu ứng dương ở 25 lớp, bootstrap lớp 10.000 lần. Đây là độ dịch có dấu theo từng nguồn, không phải tăng mAP hoặc tăng xác suất thắng trung bình. Không có ước lượng suy biến, sai số chuẩn Euclid của đẳng thức chiếu tối đa 3,25 × 10⁻⁷. Dấu khớp 100% là kiểm tra đại số vì ảnh nguồn cố định, không phải độ chính xác dự báo thứ hạng. Điều cần kiểm chứng là ảnh hưởng lên tỷ lệ thắng và chênh với hoán vị. Chưa cho thấy cách khử có lợi cho retrieval. Xem [kế hoạch](plan.md), [số liệu](decision.json), [P209](../P209/README.md).
