# P452 · Khi hai sketch cùng đoán một từ sai

Chỉ hậu kiểm có nhãn. Trên P449, giữ các cặp khác lớp nhưng cùng từ dẫn đầu. Với i cố định, so chênh logit i trừ j với chênh khi thay j bằng từng sketch khó cùng lớp j nhưng khác từ dẫn đầu, lấy kỳ vọng đều. Trung bình cặp của mỗi neo rồi lấy trung bình các neo.

|Chỉ số|Ext-1|Ext-2|
|---|---:|---:|
|Số neo và số cặp có thứ tự|383 và 1.166|394 và 1.546|
|Phân biệt hai tên, cùng từ đầu|85,72%|82,31%|
|Hit32 trên toàn bộ 32.875 từ|2,91%|3,75%|
|Hit32 theo đối chứng khác từ đầu|2,19%|2,92%|
|Chênh điểm phần trăm và CI 95%|+0,72 [−0,43, 3,01]|+0,83 [−1,45, 3,97]|
|Cùng vượt tên của i ở cả hai sketch|78,11%|79,23%|
|Cùng vượt tên của i khi khác từ đầu|76,43%|77,65%|

Loại theo [tiêu chí](plan.md). Dù có nhiều từ cùng vượt, ghép theo từ đầu không đạt mức hơn đối chứng 5 điểm phần trăm. Không so hai tỷ lệ có số lựa chọn khác nhau để suy ra nguyên nhân. Không coi phép trừ liên ảnh là cách suy luận. Bootstrap 10.000 lượt theo lớp neo, có điều kiện trên tập đối chứng, seed 42. Chạy launch.py, fetch.py, report.py sau P449. Xem [bảng](results.csv).
