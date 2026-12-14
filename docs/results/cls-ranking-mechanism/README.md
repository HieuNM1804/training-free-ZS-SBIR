# Thay query cứu những cặp nào?

Khi giữ nguyên [phân bổ lại attention trên patch (AR)](../cls-redistribution-control/README.md) và thay query cuối bằng query cố định, tỷ lệ hai sketch cùng tự chọn đúng ảnh tăng **2,734 / 3,040 điểm phần trăm**. Nhưng tỷ lệ ghép đúng nếu mỗi photo chỉ được chọn một lần giảm **0,879 / 0,379 điểm** trên cùng các cặp. Thước đo nào được cải thiện phụ thuộc vào ràng buộc của bài toán.

## Cách đo

Với hai sketch và hai photo nguồn khác nhau, gọi a và b là mức mỗi sketch ưu tiên nguồn của mình so với nguồn kia. Đặt M = (a+b)/2 và D = (a−b)/2. Theo [phân rã 2×2 đã có trong nghiên cứu về Winoground](https://arxiv.org/html/2611.30538v1), ghép đúng chỉ cần M dương. Nếu chọn độc lập, cả hai đúng khi M > |D| và cả hai sai khi M < −|D|. Khi |M| < |D|, hai sketch chọn cùng một ảnh. Dương ở M nhưng cùng chọn một ảnh là trường hợp có đủ bằng chứng cho phép ghép có ràng buộc, trong khi một trong hai truy vấn đang thất bại.

Phân tích toàn bộ **8.029.420 / 7.693.378** cặp sketch có thứ tự trong cùng lớp với ảnh nguồn khác nhau. Tính riêng **192.928.738 / 153.362.588** cặp khác lớp. Tất cả bản vẽ có dòng riêng kể cả khi vẽ cùng một vật thể. Phép so sánh hòa được tính nửa điểm, coi hai lượt chọn độc lập. Mỗi tỷ lệ lấy tổng số lần tương ứng chia tổng số cặp, vì số đối thủ có thể khác nhau. Cặp đảo thứ tự không phải quan sát độc lập.

| Cách đọc | Ghép đúng (%) | Cả hai tự chọn đúng (%) | Chọn cùng một ảnh (%) | Cả hai sai (%) |
|---|---:|---:|---:|---:|
| CLS gốc | 71,43 / 72,54 | 14,48 / 15,16 | 82,39 / 82,04 | 3,14 / 2,80 |
| CLS sau AR | 72,24 / 73,83 | 18,76 / 20,67 | 77,58 / 75,80 | 3,66 / 3,53 |
| CLS sau AR và thay query | 71,36 / 73,45 | 21,50 / 23,71 | 74,08 / 72,07 | 4,42 / 4,21 |
| Thông điệp patch sau AR | 71,54 / 73,37 | 25,08 / 28,01 | 69,53 / 66,71 | 5,39 / 5,28 |
| Thông điệp patch sau AR và thay query | 70,97 / 73,36 | 27,28 / 30,00 | 66,59 / 64,36 | 6,13 / 5,65 |

Số trước / sau dấu gạch là Ext-1 / Ext-2. Đây là năm cosine trực tiếp không dùng text hay mốc. Hàng hai và ba giữ đủ residual, bias và MLP. Với hai hàng đó, khoảng 95% của biến thiên tỷ lệ cả hai đúng là [2,063, 3,423] / [2,022, 4,252]. Biến thiên tỷ lệ ghép đúng có khoảng [−1,242, −0,496] / [−0,754, −0,010]. Giá trị sát 0 ở Ext-2 cần thận trọng, nhất là khi đã chạy nhiều đối chứng. Xét các cặp khác lớp, cả hai tự chọn đúng tăng 4,809 / 4,688 điểm và ghép đúng chỉ tăng 0,028 / 0,009 điểm.

## Tách các cặp được cứu và bị mất

Giữ AR và chỉ thay query trên CLS. Gọi B là trường hợp ban đầu hai sketch cùng chọn một ảnh dù M dương.

| Sự kiện trên các cặp trong lớp | Ext-1 | Ext-2 |
|---|---:|---:|
| Từ chưa cùng đúng sang cùng đúng, % mọi cặp | 7,054 | 7,323 |
| Từ cùng đúng sang chưa cùng đúng, % mọi cặp | 4,320 | 4,283 |
| B trong số cặp ban đầu chưa cùng đúng | 65,82% | 67,01% |
| B trong số cặp vừa được cứu | 95,73% | 96,07% |
| Tỷ lệ được cứu nếu ở B | 12,63% [11,09, 14,20] | 13,23% [11,19, 15,36] |
| Tỷ lệ được cứu nếu thất bại ban đầu ở ngoài B | 1,09% [0,93, 1,26] | 1,10% [0,90, 1,29] |
| Dòng ròng giữa B và cùng đúng, % mọi cặp | 2,720 | 3,012 |

Nhóm B chiếm gần hai phần ba số thất bại nhưng hơn 95% số cứu được. Từ tổng chuyển vào trừ tổng chuyển ra, riêng chuyển đổi giữa B và trạng thái cùng đúng giải thích 2,720 / 3,012 trong mức tăng 2,734 / 3,040 điểm. Đồng thời cả hai sai cũng tăng. Các số này phù hợp với việc hai sketch bớt chọn cùng một ảnh theo cả hai chiều. Chưa thể kết luận phương pháp đã nhận ra thêm chi tiết phân biệt vật thể.

[Mã phân rã](../../../tf_sbir/cls_ranking_mechanism.py) cũng đổi chéo M và D. Phần đóng góp của hai phép đổi phụ thuộc thang điểm giữa các cách đọc. Ví dụ nhân cả a và b của cách đọc mới với cùng một số dương giữ nguyên quyết định thật nhưng có thể đổi kết quả khi chỉ thay M. Vì thế các phát biểu trên dựa vào chuyển trạng thái quan sát trực tiếp.

## Phạm vi

Các tỷ lệ này không phải mAP, không chấm lại thứ hạng gallery. Mỗi descriptor vẫn được tính độc lập. Nhãn và chỉ số nguồn chỉ dùng để lập bảng sau khi mã hóa. Xem [chấm trên toàn bộ gallery](../cls-redistribution-control/README.md) gồm cả các dòng photo trùng. Không bỏ ảnh khỏi dữ liệu chính thức. Chỉ Sketchy thăm dò, seed 42, hai T4 Kaggle, ViT-B/32 đóng băng. Khoảng 95% trong lớp lấy mẫu lại 5.000 lần ở cấp lớp, tính lại tỷ số lần nào cũng dùng đủ đối thủ cùng lớp. Với cặp khác lớp báo cáo mô tả vì một cặp liên quan tới hai lớp.

[Mã thí nghiệm](../../../experiments/cls_ranking_mechanism/study.py) · [Ext-1](results/pairs-sketchy_1.json) · [Ext-2](results/pairs-sketchy_2.json) · [Đối chứng từng cặp gồm trường hợp hòa](../../../tests/test_cls_ranking_mechanism.py)

```powershell
python -m experiments.cls_ranking_mechanism.verify
python -m pytest tests/test_cls_ranking_mechanism.py -q
```
