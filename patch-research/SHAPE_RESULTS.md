# Xác nhận nhóm patch bằng đường biên

[Thiết kế](SHAPE_PROTOCOL.md) · [Tạo hai bản đường biên](patchstudy/shape_bank.py) · [Đánh giá](patchstudy/shape_test.py) · [Ext-1](patchstudy/shape_test_1.json) · [Ext-2](patchstudy/shape_test_2.json)

**Dừng xác nhận nhóm patch bằng CLS trên đường biên.** Phép chính thấp hơn mở rộng FP 14,53 [10,21, 19,19] và 6,60 [2,96, 10,14] điểm mAP. Đổi sang FP trên đường biên cũng chưa vượt mở rộng FP. Bảng trình bày mAP toàn gallery và mAP trên nhóm khó được định nghĩa trước bằng top 200 của FP trừ trung bình.

| Truy vấn | Ext-1 | Ext-2 | Khó 1 | Khó 2 |
|---|---:|---:|---:|---:|
| FP | 69,16 | 64,69 | 18,00 | 23,25 |
| Mở rộng FP | 78,67 | 69,25 | 21,00 | 18,29 |
| CLS trên đường biên | 21,52 | 49,31 | 6,57 | 24,17 |
| FP trên đường biên | 33,85 | 63,48 | 10,83 | 33,88 |
| Dùng 200 ảnh theo CLS đường biên để lấy tâm RGB | 54,24 | 52,16 | 16,25 | 22,20 |
| Dùng 200 ảnh theo FP đường biên để lấy tâm RGB | 68,57 | 65,24 | 27,49 | 33,87 |
| Nhóm từ patch, xác nhận bằng FP RGB | 72,26 | 63,08 | 22,02 | 20,49 |
| Nhóm từ patch, xác nhận bằng CLS đường biên | 64,14 | 62,64 | 19,96 | 24,35 |
| Như trên, tráo ghép đường biên | 63,98 | 53,49 | 25,33 | 24,85 |
| Như trên, xoay patch | 75,06 | 67,63 | 21,41 | 21,73 |
| Nhóm từ patch, xác nhận bằng FP đường biên | 71,92 | 68,79 | 24,98 | 30,89 |

Trong nhóm khó, khi có đề xuất chứa trên 100 ảnh đúng, CLS đường biên chọn trúng ở 184/1.812 và 557/2.530 trường hợp. Tráo ghép đạt 449 và 744, vì vậy thay đổi so với chọn qua FP chưa đủ bằng chứng. Dùng FP trên đường biên để tạo nhóm trực tiếp cho mAP khá hơn trong nhóm khó nhưng mất điểm toàn tập. Nhóm này được xác định từ lỗi của chính FP, có thể làm mức bổ sung trông lớn hơn. Không sử dụng điều kiện nhóm để ra quyết định lúc truy hồi.

Chạy trên training-free.ipynb với NVIDIA A100-SXM4-40GB. Nhánh research/sketch-shape-confirmation. [Cách chuẩn bị](CONDITIONAL_RESULTS.md) dùng gallery_fp, ce_tokens và ce_native. Chạy tiếp shape_bank rồi shape_test với cùng quy ước log. Mã hóa 92b83673 dùng [hai bộ thông số cố định](ab_src/tf_sbir/data.py), 10 worker CPU, 192 photo mỗi lô, 384 bản đường biên, [bản ghi 1](patchstudy/shape_bank_1.json) và [bản ghi 2](patchstudy/shape_bank_2.json). Giao thức 9629c948, chấm 2142c8f1. Bootstrap 95% theo lớp, 10.000 lượt, seed 42. Các điểm thăm dò xếp ổn định trên GPU. Cả hai split Sketchy dùng để phát triển.
