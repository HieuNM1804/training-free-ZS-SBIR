# P480 · Khóa ảnh nguồn và cặp từ

Ở cả hai phía, chỉ xét nguồn có bản vẽ khác trong nhóm tên đúng hạng 1–32 và nhóm sau 512. So mọi cặp bản vẽ thay thế trên cùng nguồn, cùng hai từ thay thế và cùng đối tác. Mỗi neo một phiếu. Chỉ dùng nhãn khi hậu kiểm.

|Đo lường|Ext-1|Ext-2|
|---|---:|---:|
|Số neo và số lớp|927, 23|1.112, 18|
|Cặp xung đột|102.338|110.107|
|Tỷ lệ biên đúng khi tên sau 512|54,70%|57,90%|
|Khi tên trong 32|73,44%|73,11%|
|Chênh điểm phần trăm|18,73 [17,38, 20,27]|15,21 [13,99, 16,73]|

CI theo lớp neo, 10.000 lượt seed 42 với đối tác cố định. Đây là khác biệt có điều kiện, không phải mAP hay bằng chứng tên lớp gây ra thay đổi. Chạy `python -B report.py` với P479. [Bảng](results.csv).
