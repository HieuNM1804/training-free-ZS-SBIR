# P1096 | Kích hoạt ở các patch kề nhau có phân biệt được đối thủ của DD?

**Loại.** Mẫu 1.000 / 840 sketch, toàn gallery, OpenAI ViT-B/32 trên research.ipynb. Đo tích của hai giá trị cổng sigmoid đã trừ trung bình tại 84 cặp kề, trừ kỳ vọng khi tráo vị trí. Mỗi tọa độ là một kênh của MLP trước c_proj. Xem [kế hoạch](plan.md) và [CSV](summary.csv).

|Đọc block 11|mAP toàn mẫu Ext‑1 / Ext‑2|AUC trước đối thủ khi hạng DD >32|
|---|---:|---:|
|Tương quan lân cận|35,03 / 41,33|46,59 / 51,88|
|Tráo vị trí|8,53 / 22,53|50,60 / 49,97|
|Phương sai|42,68 / 47,52|45,57 / 49,86|
|FP|69,15 / 65,26|52,17 / 59,07|

Trên 295 / 312 sketch lọc theo hạng DD, chênh AUC so với tráo vị trí là −4,01 [−10,17, 1,95] / +1,91 [−6,33, 9,24]. CI ghép theo lớp 10.000 lượt seed 42. Chênh mAP toàn mẫu không chứng minh tín hiệu này giúp khi gặp đối thủ cụ thể. Kiểm tra bốn hàng điểm và AUC gốc sai số bằng 0. Cách chạy như P1095, thay tên thư mục Kaggle bằng ph1096a. Không chấm TU.
