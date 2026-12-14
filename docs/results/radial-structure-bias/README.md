# Bố cục quanh tâm ảnh có thể ưu ái cùng một photo

Trong [phép đọc sketch ở block 0 và photo ở block 8](../relation-origin/README.md), phần chênh lệch điểm giữa hai ứng viên chung cho mọi sketch chiếm 21,05% / 22,39% tổng bình phương chênh lệch. Trừ kỳ vọng chỉ dựa trên khoảng cách tới tâm làm tỷ lệ này giảm còn 3,07% / 3,69%. Số truy vấn tìm đúng photo mẫu trong top 10 chỉ tăng 28 / 6. Khi kết hợp với điểm theo lớp, mAP pilot vẫn thấp hơn mốc chưa dùng quan hệ không gian.

## Cách tính kỳ vọng

[On the Distribution of Salient Objects in Web Images](https://pmc.ncbi.nlm.nih.gov/articles/PMC4511676/) nghiên cứu vị trí gần tâm của vật thể nổi bật trong ảnh. Giả thuyết ở đây là khi cả hai miền thường bố trí vật thể gần tâm, hai ảnh không liên quan vẫn có thể có quan hệ không gian giống nhau.

Lưới 7 × 7 có 10 giá trị bình phương khoảng cách tới tâm. Chia 1.176 cặp vị trí i < j theo hai bán kính không xét thứ tự. Có 54 nhóm vì chỉ có một vị trí ở tâm. Gọi U là ma trận chỉ thị nhóm có cột chuẩn hóa L2. Với vector quan hệ z của từng ảnh sau khi loại ảnh hưởng vị trí và độ dời, tính a = Uᵀz và b = z − Ua.

```text
z_sketch · z_photo = a_sketch · a_photo + b_sketch · b_photo
```

Nếu gán lại các giá trị của **đồ thị quan hệ đã tính** theo một hoán vị đều của vị trí trong từng bán kính, mỗi cạnh có kỳ vọng bằng trung bình của nhóm. Do đó tích hai vector a là điểm kỳ vọng khi giữ thông tin bán kính. Tính trực tiếp bằng đại số. Không lật, xoay hay thay ảnh. Hoán vị chỉ diễn giải kỳ vọng sau bước tính z. Trừ điểm này để lấy tích hai vector b, giữ nguyên độ lớn. Đối chứng âm gán ngẫu nhiên bán kính cho các vị trí một lần với seed 42, giữ nguyên kích thước nhóm.

[Mã tính](../../../tf_sbir/radial_structure_bias.py) · [Kiểm thử với mọi hoán vị trên lưới nhỏ](../../../tests/test_radial_structure_bias.py)

## Kết quả cấu trúc trên toàn bộ truy vấn

| Điểm | Tỷ lệ bình phương chênh lệch chung Ext-1 / Ext-2 | Số trúng top 10 Ext-1 / Ext-2 |
|---|---:|---:|
| Ban đầu | 21,05% / 22,39% | 676 / 769 |
| Chỉ kỳ vọng theo bán kính | 52,91% / 53,05% | 41 / 48 |
| Trừ kỳ vọng thật | 3,07% / 3,69% | 704 / 775 |
| Chỉ kỳ vọng theo bán kính tráo | 12,27% / 13,44% | 146 / 166 |
| Trừ kỳ vọng trên lưới tráo | 21,02% / 22,26% | 669 / 756 |

Tỷ lệ chung là phương sai theo photo của điểm trung bình qua truy vấn, chia cho trung bình qua truy vấn của phương sai theo photo. Chỉ tính sau khi xếp hạng. Chênh lệch trúng mẫu khi trừ kỳ vọng thật so với giữ nguyên là +0,197 [0,000, 0,404] và +0,047 [−0,301, 0,370] điểm phần trăm. So với trừ trên lưới tráo là +0,247 [0,021, 0,488] và +0,150 [−0,191, 0,463]. Chưa có bằng chứng chắc chắn về lợi ích truy hồi trên cả hai split.

[Ext-1](results/radial-sketchy_1.json) · [Ext-2](results/radial-sketchy_2.json)

## Kết hợp với phương pháp chính

Đạt điều kiện pilot về chiều thay đổi tỷ lệ chung và số trúng trên cả hai split. Giữ [điểm phương pháp chính](../local-lexical-agreement/README.md), thử nhân exp(s − 1) với s tương ứng. Đối chứng cùng độ lớn dùng hướng z gốc và độ dài của b cho mỗi ảnh.

| Thành phần | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Chưa thêm cấu trúc | 76,541 / 80,931 | 75,905 / 73,413 |
| Toàn bộ cấu trúc | 76,442 / 80,995 | 75,828 / 73,429 |
| Chỉ bán kính | 76,488 / 80,913 | 75,910 / 73,454 |
| Trừ kỳ vọng | 76,504 / 80,984 | 75,788 / 73,450 |
| Cùng độ lớn, hướng gốc | 76,475 / 80,988 | 75,834 / 73,460 |
| Chỉ bán kính tráo | 76,541 / 80,935 | 75,909 / 73,432 |
| Trừ kỳ vọng tráo | 76,452 / 81,003 | 75,845 / 73,424 |

Với 800 / 672 sketch cố định, phương pháp trừ kỳ vọng có trung bình 76,146, thấp hơn 76,223 khi chưa thêm cấu trúc. Dừng nhánh này trước lượt mAP đầy đủ và TU. Chênh lệch theo lớp của thành phần riêng lẻ và kết quả sau khi nhân các điểm khác có thể khác nhau. Giảm tỷ trọng chung cũng có thể loại tín hiệu thật, chẳng hạn kích thước tương đối của vật thể.

[Pilot Ext-1](results/pilot-sketchy_1.json) · [Ext-2](results/pilot-sketchy_2.json)

Hai T4 trên Kaggle, seed 42, CLIP ViT-B/32 đóng băng. Dùng đủ 14.179 / 12.694 sketch để chẩn đoán, 17.100 / 12.552 photo gồm mọi dòng trùng. Top 10 dùng hạng trung bình nếu hòa và ngưỡng nhỏ hơn 11. Nhãn và ID dùng để chọn mẫu và đo sau khi có điểm. Bootstrap theo lớp 5.000 lần, không hiệu chỉnh cho lựa chọn sau thăm dò trên hai split có bốn lớp chung. Phần kết hợp dùng cùng 601 từ và 4.096 mốc photo seen, không điều chỉnh k và β.

```powershell
python -m experiments.radial_structure_bias.verify
python -m pytest -q tests/test_radial_structure_bias.py
```
