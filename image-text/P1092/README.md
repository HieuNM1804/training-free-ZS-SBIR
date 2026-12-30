# P1092 | Hạng sau 32 và bằng chứng từ trong top 32 DD

Hậu kiểm theo nhãn. Trên 1.902 / 1.389 sketch có tên thật sau hạng 32 DD và AP dưới 50 ở cả 35 cách đọc, xét từ có AP >= 50 cho một lớp trên cả hai nửa gallery P302. Không suy diễn từ đó là từ đồng nghĩa. P1091 dùng hạng N49, ở đây hạng và mất mát đều theo DD.

|Chỉ số|Ext‑1|Ext‑2|
|---|---:|---:|
|Chỉ có từ đạt ở lớp khác|65,67%|51,91%|
|Tỷ trọng điểm mất trong nhóm do các sketch này|68,13%|53,29%|
|Tỷ lệ có từ cho lớp đúng|33,02%|48,09%|
|Tỷ lệ cho một lớp sai ngẫu nhiên|11,71%|19,85%|

Hậu kiểm bổ sung sau khi xem kết quả. Giữ cùng số từ đạt trên từng lớp, lấy theo AP kém hơn trong hai nửa, 25 từ ở Ext‑1 và 114 ở Ext‑2. Tỷ lệ chỉ có từ đạt ở lớp khác thành 55,99% / 71,13%. Chênh lệch tỷ lệ lớp đúng với một lớp sai ngẫu nhiên còn +6,89 [2,66, 11,83] / +13,44 [4,88, 22,46] điểm phần trăm. Bootstrap lớp 10.000 lần, seed 42. Tỷ lệ bất kỳ lớp sai có lợi thế về số cơ hội. Không dùng kết quả làm bộ lọc. Chạy audit.py và balanced.py với dữ liệu như P1091.
