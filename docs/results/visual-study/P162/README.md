# P162 · Thông tin về đúng cặp vẫn còn dù hai sketch cùng ưu tiên một ảnh

Chọn cố định một sketch trên mỗi ảnh nguồn ở Ext‑1, 100 nguồn mỗi lớp. Ghép hết 123.750 cặp trong lớp. Cặp i,j có hai biên đúng x và y, mỗi cái so đúng nguồn với nguồn kia. C=(x+y)/2 loại mọi độ lệch cộng theo hàng và cột. D=(x−y)/2. C dương cho biết ghép thật thắng ghép chéo theo tổng. C>|D| mới cho hai lựa chọn đúng cùng lúc.

|Đầu đọc|C × 1.000|Ghép đúng theo tổng|Đúng cả hai|
|---|---:|---:|---:|
|CLIP|11,27|71,40%|14,47%|
|B10|37,39|75,09%|30,78%|
|FP|34,70|71,42%|27,45%|
|Psham|36,71|72,38%|29,36%|

H1, H2, H4 qua. FP trừ B10 giảm 3,68 [2,43, 4,94] điểm ghép đúng dù biên giữa lớp tăng. H3 trượt vì VP trừ VQ có cận trên 0,016 điểm. Không suy ra photo là nơi duy nhất gây lỗi. Đối chứng dịch tuần tự trong lớp ở Psham đạt 53,11%. Hậu kiểm 128 hoán vị ngẫu nhiên mỗi lớp đạt 49,89% [49,77, 50,00].

Trong 89.569 cặp Psham có C dương, 53.232 cặp chỉ một chiều đúng. Đo hiệu điểm giữa hai photo trên 98 sketch còn lại trong lớp. Giá trị trung bình dự đoán đúng dấu D của 48.303 cặp, đạt 90,74% [88,96, 92,35]. Lấy hiệu D trừ trung bình này giảm 81,37% [75,58, 85,40] tổng bình phương trên các cặp đã chọn. Đo trên hai nửa 49 sketch cho dấu khớp 96,92%. Phép này chỉ chẩn đoán, tuyệt đối không chuyển sang điểm truy hồi.

Kaggle CPU offline, bootstrap ghép 25 lớp, 10.000 lượt seed 42. AP trong decision.json thuộc 2.500 sketch đã chấm trên toàn gallery ở P158. Bài toán chính vẫn là truy hồi theo lớp. [Khóa](plan.md) · [Đối chứng sau đo](interaction.json) · [Số liệu](decision.json).
