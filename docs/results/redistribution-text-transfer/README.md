# Một CLS tốt hơn cho ảnh–ảnh có thay được CLS đọc từ không?

## Thí nghiệm tách các đường tính điểm

Thay cả hai phía bằng một trong ba CLS đã [đo riêng trên toàn bộ Sketchy](../cls-redistribution-control/README.md). AR bỏ tự chú ý của CLS cuối rồi chuẩn hóa trên các patch. Bản cố định cũng dùng AR nhưng lấy query từ CLS đầu vào. Cả ba vẫn có residual, bias và MLP cuối. Dùng đúng từ điển Open Images, mỗi từ một prompt drawing và một prompt photo. Không dùng mốc, phản chiếu hay đọc từ cục bộ.

T là cosine giữa vector truy vấn B1 (k = 601, β = 30) và CLS của photo. W là tích vô hướng giữa hai phân bố trên 601 từ, lấy softmax của 100 lần cosine tới các prompt tương ứng. Từng ô là mAP của cùng 800 / 672 sketch, mỗi lớp 32 truy vấn, với đầy đủ 17.100 / 12.552 dòng photo chính thức. Pilot này khác phân bố lớp của kết quả toàn tập.

| Biểu diễn dùng ở hai phía | Ảnh–ảnh | T | W | T × W |
|---|---:|---:|---:|---:|
| CLS gốc | 30,198 / 36,110 | 68,133 / 69,699 | 73,478 / 72,723 | 73,746 / 72,382 |
| AR | 48,379 / 55,473 | 69,551 / 68,312 | 73,138 / 69,592 | 73,676 / 70,166 |
| AR và query cố định | 60,028 / 62,250 | 70,647 / 67,643 | 73,310 / 67,961 | 74,145 / 69,017 |

Thay query sau AR tăng 11,649 [8,859, 14,605] / 6,777 [4,071, 9,733] điểm ảnh–ảnh. Ở W, cùng thay đổi cho +0,172 [−1,073, 1,393] / −1,631 [−2,956, −0,568]. Ở T × W, chênh lệch là +0,470 [−0,756, 1,711] / −1,148 [−2,529, 0,027]. Bằng chứng giảm rõ nhất trên Ext-2 nằm ở W. Khoảng cho tích ở cả hai split chứa 0.

Lấy CLS gốc làm mốc, đổi riêng T, riêng W rồi đổi cả hai. Trung bình theo hai thứ tự, W đóng góp +0,279 [−1,372, 2,026] / −3,000 [−5,696, −0,608] trong biến thiên của T × W. Phần T là +0,120 / −0,365 điểm. Trong phép đổi chéo **phía ảnh** cho điểm W, đóng góp phía sketch là −0,442 / −3,900 và phía photo là +0,273 / −0,862. Hai phân rã trả lời hai câu hỏi khác nhau.

## Cùng lúc thay độ tập trung và tên từ

| Miền | Entropy gốc → cố định (nat) | Xác suất lớn nhất gốc → cố định | Đổi từ đầu (%) |
|---|---:|---:|---:|
| Sketch Ext-1 | 3,046 → 1,854 | 0,373 → 0,555 | 26,88 |
| Sketch Ext-2 | 3,198 → 2,064 | 0,339 → 0,507 | 26,79 |
| Photo Ext-1 | 1,841 → 1,283 | 0,598 → 0,691 | 18,30 |
| Photo Ext-2 | 1,604 → 1,271 | 0,641 → 0,685 | 19,06 |

Hai split có thay đổi gần nhau về độ tập trung và số lần đổi từ đầu, nhưng mAP thay đổi khác nhau. Các số này chưa xác định vì sao W giảm. Có thể kiểm tra bằng cách giữ toàn bộ dãy xác suất đã sắp xếp của một cách đọc rồi gán cho các từ theo thứ tự của cách đọc kia, trên cùng một ảnh. Thí nghiệm trên cũng không thay thế [cấu hình chính](../static-patch-read/README.md), vốn giữ riêng đường từ và đường thị giác.

[Mã và kế hoạch](../../../experiments/redistribution_text_transfer/study.py) · [Ext-1](results/text-sketchy_1.json) · [Ext-2](results/text-sketchy_2.json). Kaggle T4, seed 42, mAP@all / mAP@200, giữ mọi ảnh trùng. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp, chưa hiệu chỉnh nhiều phép thử. Không chấm TU.

```powershell
python -m experiments.redistribution_text_transfer.verify
```
