# P913–920 · Độ tập trung của từ và sai lệch do ghép cặp

[P913](bounds.csv) phân tích 12 cách đọc đã lưu trên toàn tập. 2.251 / 2.122 sketch dưới 50 AP ở cả 12 cách đọc chiếm 13,22 / 15,33 điểm mAP mất so với 100. Dùng nhãn để chọn tốt nhất trong 12 chỉ thu lại 0,85 / 1,51 điểm ở nhóm này. Hạng 0 là thiếu tên. Hạng 32 vẫn nằm trong top 32. Chỉ hậu kiểm.

[P914–915](effects915.csv) và [P916](matches916.csv) dùng mẫu P871 1.000 / 840 sketch và toàn gallery, F49 photo, N49 sketch, drawing β=90. Không qua tiêu chí lợi thế logit và cosine thị giác. [P917](norm917.csv) với tên sau hạng 32 ở cả bốn cách đọc, dot trừ cosine là +11,67 / +9,94 điểm trên 223 / 248 sketch. Đây là so sánh hai baseline.

[P918](parts918.csv) trừ trung bình log chuẩn photo trong lớp sau chấm. [P919](rematched919.csv) tráo trước khi ghép vẫn cho tỷ lệ thắng 72,36% / 72,87% ở nhóm sau 32, so 72,93% / 72,71% thực. Chỉ tráo sau ghép không kiểm soát được việc cosine chia cho chuẩn. Một lần tráo với seed 42. Không dùng chuẩn đã tráo hay nhãn lúc truy hồi.

[P920](parts920.csv) ghép theo cosine thị giác với nội suy. Cùng 655 / 738 truy vấn, tỷ lệ thắng của độ lệch log chuẩn ở top 200 trừ phần sau là +20,79 / +13,51 điểm phần trăm. CI 95% [16,28, 25,45] / [7,99, 18,82], bootstrap ghép lớp 10.000 seed 42. Mốc hạng tính theo cosine thị giác. Không suy ra độ tin cậy phổ quát hay tác động nhân quả.
