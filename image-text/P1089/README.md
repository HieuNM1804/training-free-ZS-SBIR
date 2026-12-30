# P1089 | Chọn theo AP có nhãn trên cùng nhóm sketch

Hậu kiểm trên pilot các P1083, 1084, 1087, 1088. Lấy AP lớn nhất từng sketch giữa bốn giả thuyết chính đã khóa và mốc trong bảng. Mỗi lần chọn giữ nguyên một bảng hạng. Không triển khai làm phương pháp. [CSV](summary.csv).

|Mốc|Ext‑1 trước và sau|Ext‑2 trước và sau|
|---|---:|---:|
|P376|75,185 → 77,558|80,057 → 86,029|
|Chọn theo nhãn giữa 35 cách đọc P1063|81,347 → 81,752|89,895 → 90,502|

Trong 51/300 và 18/252 sketch trượt 50 AP ở cả 35 cách đọc, chỉ 3 và 2 sketch vượt hoặc bằng 50 nhờ một trong bốn đề xuất. Ngay cả lựa chọn biết đáp án so với 35 cách đọc cũng chỉ thêm 0,41 [0,20, 0,65] và 0,61 [0,23, 1,08] điểm. CI theo lớp, seed 42, 10.000 lượt. Chỉ là cận cho việc chọn giữa các bảng đã đo trên mẫu. Không suy ra cận cho encoder hay toàn bộ dữ liệu. Chạy audit.py --v114 <V114/full1> với dữ liệu P1063 và bốn tệp zip của mỗi split.
