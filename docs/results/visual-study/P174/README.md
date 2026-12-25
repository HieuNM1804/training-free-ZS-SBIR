# P174 · Thay đổi biên và thay đổi AP của cùng một sketch

Kiểm tra xem kết quả giữa các bản vẽ của P173 có còn đúng khi thay cách đọc trên cùng một bản vẽ. Dùng hai nửa gallery Ext‑1. Tính dấu chênh lệch chỉ báo trên nửa đầu và dấu thay đổi AP trên nửa kia, sau đó đổi vai. Lấy trung bình tỷ lệ dự báo đúng chiều tăng và chiều giảm. CI95 bootstrap ghép 25 lớp, 10.000 lần seed 42. Đây là tỷ lệ đồng thuận, không phải mAP.

|So sánh|M (%)|D (%)|D trừ M (điểm phần trăm)|Lượt tăng và giảm AP|
|---|---:|---:|---:|---:|
|FP-NP|64,70 [59,20, 70,31]|73,95 [67,11, 81,49]|9,25 [4,05, 15,44]|21043 / 7315|
|Psham-FP|61,51 [56,57, 67,06]|80,83 [75,89, 85,13]|19,33 [13,76, 24,52]|17513 / 10845|

Giả thuyết theo thứ tự H1–H4 là đạt, đạt, đạt, đạt.
M là biên trung bình, D là biên chia độ lệch chuẩn điểm khác lớp. Cả hai chỉ dùng nhãn sau chấm. Không thay đổi thứ hạng. Bản trùng được giữ nguyên và có thể nằm ở hai nửa. Dữ liệu đã tham gia phát triển. Chưa xác định nguyên nhân bên trong encoder hay khả năng chuyển bộ. Tiếp theo cần tách phần thay đổi do sketch và photo bằng can thiệp một phía, với cùng các lỗi xếp hạng.

[Khóa](plan.md) · [Số liệu](decision.json) · [Biên nhận](source.json)
