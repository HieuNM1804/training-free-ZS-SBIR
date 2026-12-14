# Bỏ tất cả mốc photo seen và dùng B1 nguyên bản

Đo trực tiếp khả năng chuyển của đầu đọc thị giác mà không có 4.096 mốc. Dùng cùng CLIP ViT-B/32, B1 lịch sử k = 601, β = 30, một prompt drawing và một prompt photo cho mỗi từ trong 601 danh từ. W là tích vô hướng hai phân bố từ softmax từ CLS nguyên bản. V là cosine trực tiếp trên thông điệp patch sau phép chiếu có gain. Đầu đọc gốc có key CLS và query cuối. Đầu đọc cố định dùng query từ CLS đầu vào trên đúng 49 patch. Cả hai không dùng thống kê ảnh ngoài truy vấn và ứng viên. Bỏ cả phản chiếu, phân bố từ cục bộ và hệ số hiệp phương sai.

| Cấu hình | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | Trúng ảnh mẫu top 10 | Trượt hoàn toàn |
|---|---:|---:|---:|---:|
| B1 | 68,460 / 73,863 | 69,887 / 67,546 | 385 / 380 | 1.075 / 691 |
| W | 74,224 / 74,633 | 71,154 / 69,706 | 178 / 312 | 1.405 / 1.068 |
| B1 × W | 74,322 / 75,765 | 71,549 / 70,301 | 303 / 362 | 1.351 / 986 |
| V gốc | 62,623 / 73,172 | 62,154 / 58,271 | 508 / 380 | 736 / 306 |
| V cố định | 69,159 / 76,854 | 64,692 / 61,531 | 533 / 490 | 688 / 330 |
| (B1 + V gốc) / 2 | 68,452 / 75,918 | 67,620 / 64,468 | 526 / 455 | 783 / 365 |
| (B1 + V cố định) / 2 | 71,878 / 77,766 | 69,351 / 66,562 | 573 / 550 | 770 / 404 |
| W × (B1 + V gốc) / 2 | 75,499 / 76,842 | 72,077 / 70,766 | 333 / 417 | 1.259 / 858 |
| W × (B1 + V cố định) / 2 | 76,069 / 77,319 | 72,426 / 71,014 | 379 / 464 | 1.270 / 858 |

So với cách đọc gốc, đổi cách đọc V tăng 6,536 [3,070, 10,283] / 2,537 [−0,236, 5,981] điểm khi chỉ dùng V. Mức tăng còn 3,427 / 1,730 điểm khi có B1, còn 0,570 / 0,349 điểm khi nhân thêm W. Thêm W nâng mAP nhưng làm giảm số lần tìm đúng ảnh mẫu từ 573 / 550 còn 379 / 464, tăng số trượt từ 770 / 404 lên 1.270 / 858.

Thêm riêng chuẩn hóa theo mốc vào V cố định, đối chiếu với [chấm đủ cả hai split](../static-patch-read/README.md), làm mAP ảnh–ảnh tăng 0,230 [−2,978, 3,396] / 3,353 [−0,780, 7,445] điểm. Không thể quy toàn bộ chênh lệch giữa hàng cuối và cấu hình đầy đủ cho dữ liệu mốc.

Hàng cuối là ứng viên đã định trước. Ext-2 dưới 75 nên dừng trước TU-Berlin. Mọi ảnh trong gallery vẫn được giữ. Đủ 14.179 / 12.694 sketch và 17.100 / 12.552 photo, hai GPU T4 Kaggle, seed 42, không gradient. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần. Ba đối chứng đầu có sai số AP tối đa 0,0000003 và trùng precision từng truy vấn với mã chấm gốc. Việc hợp nhất hai nhánh theo trung bình giữ từ thí nghiệm cũ, không dò trọng số.

[Mã chấm](../../../experiments/reference_free_read/study.py) · [Ext-1](results/clean-sketchy_1.json) · [Ext-2](results/clean-sketchy_2.json)

```powershell
python -m experiments.reference_free_read.verify
```
