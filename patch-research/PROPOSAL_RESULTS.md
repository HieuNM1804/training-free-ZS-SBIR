# Patch tìm được nhóm đúng nhưng FP hiếm khi chọn trúng

[Thiết kế](PROPOSAL_PROTOCOL.md) · [Mã](patchstudy/proposal.py) · [Ext-1](patchstudy/proposal_1.json) · [Ext-2](patchstudy/proposal_2.json)

**Dừng bộ chọn tâm gần FP nhất.** Trên hai tập phát triển, cách này kém mở rộng truy vấn bằng chính FP lần lượt 6,42 [5,36, 7,63] và 6,16 [4,13, 7,98] điểm mAP. Xoay phần nằm ngoài trục FP theo seed 42 làm điểm tăng 3,66 [3,01, 4,38] và 3,59 [2,31, 4,79]. Kết quả chưa cho thấy bộ chọn khai thác được nội dung đặc thù của patch.

| Cách xếp hạng toàn gallery | Ext-1 | Ext-2 |
|---|---:|---:|
| FP gốc | 69,16 | 64,69 |
| FP trừ trung bình, chuẩn hóa lại | 70,82 | 65,94 |
| Chọn patch theo nhóm do FP đề xuất, 12/200/400 | 74,36 | 69,80 |
| Mở rộng FP như đợt trước | 78,67 | 69,25 |
| Mở rộng FP đã trừ trung bình và chuẩn hóa hai phía | 78,92 | 69,11 |
| Dùng tâm của patch gần FP nhất | 75,28 | 67,15 |
| Dùng trung bình 12 tâm | 74,11 | 66,25 |
| Chọn tâm gần FP, patch thật | 72,26 | 63,08 |
| Chọn tâm gần FP, patch phản chiếu | 71,43 | 61,65 |
| Chọn tâm gần FP, patch xoay | 75,92 | 66,67 |

## Nhóm khó

Xác định khi chấm bằng điều kiện dưới 100 ảnh đúng trong 200 ảnh đầu theo FP trừ trung bình gallery, chưa chuẩn hóa lại photo. Một đề xuất thành công phải chứa trên 100 ảnh đúng trong 200. Mỗi sketch có 12 đề xuất. Số đề xuất thành công tối đa cho biết khả năng bao phủ của tập ứng viên, không cho biết có thể nhận ra đề xuất nào đúng khi truy hồi.

| Phép đo | Ext-1 | Ext-2 |
|---|---:|---:|
| Số sketch khó | 3.158 | 4.407 |
| Có ít nhất một đề xuất thành công | 1.812 | 2.530 |
| Chọn được một đề xuất thành công | 119 | 170 |
| Tỷ lệ chọn trúng khi có sẵn | 6,57% | 6,72% |
| P@200 của đề xuất tốt nhất theo nhãn, trung bình trên nhóm khó | 56,78 | 55,46 |
| P@200 của đề xuất được chọn | 15,15 | 19,65 |

Các đề xuất cùng sketch có thể trùng nhau. Một sketch có thể có nhiều đề xuất đúng, vì vậy tỷ lệ chọn ngẫu nhiên có điều kiện không mặc định bằng 1/12. Nhóm khó được chọn theo lỗi FP. Kết quả trong nhóm này không thay thế đánh giá toàn tập.

Chạy trên Colab A100-SXM4-40GB, training-free.ipynb, research/sketch-patch-proposals, giao thức ada3e05b, mã 5068e67a. Dùng [gallery_fp và ce_tokens](CONDITIONAL_RESULTS.md) rồi chạy python -Bu "$code/proposal.py" trong cùng thư mục đầu ra. Sắp hạng ổn định trên GPU, mỗi lô 128 bộ token độc lập, khoảng 95% bootstrap theo lớp seed 42. Không chấm TU-Berlin.
