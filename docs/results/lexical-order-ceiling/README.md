# Trùng từ hay cùng có phân bố từ tập trung?

Với cùng 601 từ, điểm W = pᵀr phụ thuộc cả tên từ lẫn độ tập trung xác suất. Nếu được phép gán lại từ tùy ý, W lớn nhất khi hai dãy xác suất được xếp cùng thứ tự. Đặt C bằng tích vô hướng hai dãy đã sắp xếp riêng. Đây là mức trùng tối đa khi giữ nguyên hai dãy. C không dùng tên từ và vẫn có thể ảnh hưởng đến xếp hạng vì mỗi photo có một dãy khác nhau.

Đặt A = W/C. Với hai vector dương đây là [recos, định nghĩa 4 trong Beyond Cosine Similarity](https://arxiv.org/pdf/2602.05266). Mỗi ảnh tự sắp xếp một lần, không dùng thống kê từ ứng viên khác. Để so sánh, cận Cauchy–Schwarz cho một cách tách khác, W = ‖p‖ ‖r‖ cos(p,r). Luôn có W ≤ C ≤ ‖p‖ ‖r‖. Cách chuẩn hóa đã có tiền lệ. Điều được đo ở đây là đóng góp của một thành phần bỏ qua tên từ vào lỗi tìm ảnh cùng lớp và đúng ảnh mẫu, ở hai đường tính điểm thực tế. A vẫn phụ thuộc vào giá trị xác suất.

## Đổi từng thừa số trên toàn bộ Sketchy

G là B1 mạnh ở nhóm trên. Nhóm dưới dùng nhánh B1 đối ngẫu và cosine thị giác của [cấu hình khóa](../static-patch-read/README.md), cùng hệ số hiệp phương sai. Nhóm trên dùng xác suất từ CLS gốc. Nhóm dưới dùng xác suất từ cục bộ và phép phản chiếu đã khóa. Giữ G cố định trong từng nhóm, giữ dấu khi G âm. Số trước và sau dấu gạch là Ext-1 và Ext-2.

| Điểm | mAP | Thắng trong lớp (%) | Lượt trúng ảnh mẫu top 10 | Lượt trượt top K theo lớp |
|---|---:|---:|---:|---:|
| B1 | 68,460 / 69,887 | 64,060 / 62,155 | 385 / 380 | 1.075 / 691 |
| B1 × C | 60,635 / 66,959 | 59,485 / 59,018 | 295 / 336 | 1.991 / 1.068 |
| B1 × A | 74,250 / 70,849 | 61,802 / 61,449 | 347 / 352 | 1.151 / 829 |
| B1 × W | 74,322 / 71,549 | 60,660 / 60,796 | 303 / 362 | 1.351 / 986 |
| B1 × cos(p,r) | 73,820 / 70,156 | 61,761 / 61,730 | 355 / 344 | 1.070 / 757 |
| G của bản khóa | 71,981 / 71,437 | 63,991 / 62,289 | 585 / 528 | 702 / 275 |
| G × C | 65,021 / 70,317 | 61,729 / 60,532 | 495 / 444 | 908 / 434 |
| G × A | 77,256 / 74,178 | 62,638 / 61,379 | 474 / 511 | 1.020 / 599 |
| G × W | 76,964 / 75,498 | 61,925 / 60,892 | 417 / 494 | 1.166 / 710 |
| G × cos(p,r) | 76,464 / 72,632 | 62,653 / 61,761 | 481 / 523 | 872 / 513 |

Trên bản khóa, thay W bằng A cứu 199 / 158 lượt trượt và làm mất 53 / 47 lượt trúng. Mức thay đổi tỷ lệ trượt là −1,030 [−1,617, −0,476] / −0,874 [−1,780, −0,135] điểm phần trăm. mAP thay đổi +0,292 [−0,974, 1,928] / −1,320 [−3,044, 0,616]. Hai khoảng đều chứa 0. Không chọn chuyển sang TU.

## Vì sao không thể bỏ hẳn độ tập trung?

Tách đóng góp theo hai thứ tự thêm C và A vào G. Ở bản khóa, đóng góp của C vào xác suất thắng trong lớp là −1,488 [−2,476, −0,553] / −1,122 [−1,958, −0,352] điểm phần trăm. Đóng góp của A là −0,578 / −0,275, cả hai khoảng đều chứa 0. Khi chỉ dùng B1 làm G, phần C cũng âm ở cả hai split, −2,858 / −1,895 điểm. Dãy xác suất chưa gắn tên từ có thể làm giảm khả năng phân biệt ảnh trong lớp.

Tuy nhiên trên Ext-2, khi A đã có mặt, thêm C giúp tăng mAP 1,320 điểm quan sát được. Tương tác khi thêm hai thừa số vào G là +6,669 / +2,440 điểm mAP. Hiệu quả của việc nhân thêm C vào G không dự đoán được hiệu quả khi nhân C vào GA. Chỉ số trượt, mAP theo lớp và phân biệt trong lớp cần được kiểm tra đồng thời.

[Phép tách](../../../tf_sbir/lexical_order_ceiling.py) · [Chấm trên GPU](../../../experiments/lexical_order_ceiling/study.py) · [Ext-1](results/cap-sketchy_1.json) · [Ext-2](results/cap-sketchy_2.json). T4 Kaggle, seed 42, 14.179 / 12.694 sketch, đủ 17.100 / 12.552 dòng photo kể cả trùng. mAP@all / mAP@200, K = 100 / 200. B1 dùng k = 601, β = 30. Chỉ nhóm G khóa dùng 4.096 mốc seen. Lần chạy chung nạp mốc để tính nhóm này. Mức sai khác AP trung bình tuyệt đối so với bản khóa dưới 0,000003 trên thang 0–1. Số lượt trúng mẫu top 10 khớp từng dòng. Khoảng 95% từ 5.000 lần lấy mẫu lại theo lớp, chưa hiệu chỉnh nhiều phép thử.

```powershell
python -m experiments.lexical_order_ceiling.verify
python -m pytest tests/test_lexical_order_ceiling.py -q
```
