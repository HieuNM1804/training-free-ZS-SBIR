# P08 — Giữ nguyên sketch, thay ngữ cảnh photo

Phân tích sau khi chấm 1.000 sketch, 40 sketch/lớp, 25 lớp. Chênh lệch tính theo thứ tự trái trừ phải, chỉ đổi hậu tố photo; sketch luôn short. CI 95% theo lớp, 10.000 lượt ghép cặp, seed 42. Không hiệu chỉnh nhiều so sánh; các cặp được xem sau khi có kết quả.

|Nhánh|So sánh|Δ mAP (điểm)|CI 95%|Lớp tăng|Δ đúng top 200|
|---|---|---:|---|---:|---:|
|B1|shape − plain|-0.949|[-1.475; -0.453]|5/25|-1.281|
|B1|shape − short|+0.690|[-0.204; +1.643]|14/25|+1.987|
|B1|plain − short|+1.639|[+0.644; +2.789]|17/25|+3.268|
|z|shape − plain|-0.449|[-1.308; +0.484]|8/25|-0.160|
|z|shape − short|+0.081|[-0.874; +1.059]|14/25|+0.645|
|z|plain − short|+0.531|[+0.024; +1.080]|16/25|+0.805|
|Z|shape − plain|-0.937|[-2.495; +0.590]|11/25|-1.408|
|Z|shape − short|-0.293|[-1.782; +1.252]|12/25|-0.830|
|Z|plain − short|+0.645|[-0.070; +1.446]|15/25|+0.578|

Hai hậu tố shape và plain ở đây cùng 12 token CLIP. Không có mô tả riêng của từng từ; đây là đối chứng cho lời nhắc chung về hình dáng. Xem [câu đầy đủ](fixed.csv).
