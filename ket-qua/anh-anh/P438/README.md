# P438 · Tên mới và bằng chứng đã có trong 32 từ

Phân tích sau chấm P437, phá hòa bằng ID. Giữ 14.179 / 12.694 sketch và đủ photo, gồm bản trùng. Từng số đóng góp là tổng chênh AP trong nhóm chia cho tổng số truy vấn của split. CI ghép lớp 10.000 lần seed 42.

|Đại lượng|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|Tên mới vào top 32|150|377|
|Trong số đó, từ ghép đã có|70|206|
|AP DD ở các lượt mới vào|79,241|84,425|
|Đóng góp của lượt mới vào|+0,003 [−0,008, 0,013]|+0,067 [0,002, 0,146]|
|Trần nếu chỉ hoàn thiện AP nhóm mới vào|76,471|74,989|
|Có tên nhưng trượt cả trước và sau|3.920|4.430|
|AP DD của nhóm trượt cả hai|36,011|44,618|
|Đóng góp của nhóm không có tên|+0,005 [0,000, 0,014]|−0,374 [−1,148, 0,061]|

Bước tiến về top 32 xảy ra chủ yếu trên các truy vấn vốn đã truy hồi tốt theo AP trung bình. Dù đặt AP 100 cho các ca mới vào và giữ DD ở các ca còn lại, mức tăng tối đa chỉ +0,220 / +0,463. Trần này chỉ áp dụng cho đúng tập truy vấn mới vào của P437. Hai từ gần nhau theo CLIP chưa chắc đồng nghĩa. Hai split dùng phát triển. Không dùng nhóm hậu kiểm trong suy luận. Xem [kế hoạch](plan.md), [ba cách phân xử hòa](entry.csv). Chạy launch.py, fetch.py rồi report.py sau P437 trong môi trường P376.
