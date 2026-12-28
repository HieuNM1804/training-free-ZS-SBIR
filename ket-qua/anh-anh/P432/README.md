# P432 · Cân bằng độ phủ giữa các head

Loại theo [kế hoạch](plan.md). CLIP ViT-B/32 đóng băng, 32.875 từ DD, beta 90, 1.000 / 840 truy vấn trên toàn bộ 17.100 / 12.552 photo, dot. Bootstrap ghép theo lớp 10.000 lần seed 42.

|Can thiệp tại block 12|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Cân bằng giữa head trên nhóm riêng|74,750|73,642|
|Chênh và CI 95%|−1,673 [−2,863, −0,692]|−0,866 [−2,175, 0,336]|
|Cân bằng trên nhóm lặp|76,215|74,511|
|Phân bổ đều từng head trên nhóm riêng|74,641|74,123|
|Cân bằng toàn bộ|71,770|73,446|

Độ phủ hiệu dụng trung vị ban đầu là 0,598 / 0,621. Sai số tổng cột trước ép kiểu dưới 5e-16 và sai số tổng hàng sau ép kiểu dưới 2,4e-7. Mất ròng 24 / 6 lượt trúng top 32. Dù phân bổ ban đầu không đều, ép đều tổng qua các head không giúp phục hồi nét hữu ích. Không chứng minh mọi head đều bỏ sót cùng vị trí. Không chỉnh độ mạnh.

[Sinkformers](https://arxiv.org/abs/2110.11773) dùng Sinkhorn trên attention. [Slot Attention](https://arxiv.org/abs/2006.15055) gợi ý cạnh tranh giữa các slot. Ở đây bài kiểm tra trên ma trận head × patch giữ nguyên khối lượng mỗi hàng trên nhóm được xét. Chạy start432.py cover432a rồi measure.py sau P350 và P351. [Điểm](scores.csv) và [đối chứng](vs.csv).
