# P08 · Full Sketchy Ext-1 unseen · 24/12/2026

14.179 sketch độc lập, 17.100 photo, 25 lớp, 16 cặp prompt cho mỗi hệ. 49 nhánh gồm CLIP. Kiểm tra hash, A–B–A, từ chối hai sketch trong full_report.py. Áp dụng cùng một cặp cho mọi sketch, short:plain thắng trên cả ba hệ. Khoảng bootstrap theo lớp seed 42, 10.000 lượt, giữ cả lớp; thăm dò vì đã chọn trên unseen. Không dùng TU.

|Hệ|Gốc|short:plain|Δ [95%]|Lớp tăng|Đúng vào/ra 200|shape:shape|Trần chọn theo lớp trong 16 cặp|
|---|---:|---:|---:|---:|---:|---:|---:|
|B1|68,803|70,609|1,806 [0,773;3,033]|18|20,50/16,93|68,708|72,751|
|z|78,014|78,474|0,460 [−0,044;1,008]|16|23,94/23,41|76,338|80,917|
|Z|75,101|75,747|0,646 [−0,089;1,463]|16|26,64/26,22|73,031|79,111|

Cột cuối và class_winners.csv dùng nhãn sau khi chấm, không phải ranker. Hình dạng không thắng đối chứng độ dài trung tính. Đường dẫn bằng chứng: .method-worktrees/paired-detailed-language/docs/results/one-sketch/sq_full08. Không coi tối ưu prompt là đóng góp.
