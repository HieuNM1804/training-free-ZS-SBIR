# Giữ ổn định lựa chọn từ chưa đủ để giữ ảnh đúng trong thứ hạng

Full unseen với CLIP ViT-B/32, seed 42, hai template và 601 từ Open Images. Ext-1 có 14.179 sketch và 17.100 ảnh. Ext-2 có 12.694 sketch và 12.552 ảnh. Mọi cấu hình chạy trên Kaggle L4 và dùng evaluator gốc KD-SBIR. Hai split có một phần dữ liệu chung.

| Điều kiện | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic, từng ảnh độc lập | 75,34 / 77,10 | 72,67 / 71,10 |
| 128 nhóm ảnh, giữ toàn bộ danh từ trong một tập | 80,60 / 80,13 | 75,61 / 73,28 |
| 128 nhóm ảnh, bốn tập theo thay đổi của prompt | 78,14 / 77,99 | 70,55 / 68,58 |
| Bốn tập từ chia ngẫu nhiên, cùng 128 nhóm ảnh | 77,50 / 78,09 | 73,61 / 71,46 |
| Bốn tập chia theo nghĩa trung bình của hai prompt | 77,48 / 77,28 | 70,21 / 68,00 |
| Gộp xác suất theo nhóm ảnh trước khi giới hạn lựa chọn | 77,83 / 77,79 | 71,00 / 68,69 |
| Từng ảnh độc lập, bốn tập theo thay đổi của prompt | 69,68 / 74,21 | 67,18 / 65,14 |

Thiết kế bốn tập làm giảm RMS thay đổi log-odds trên cùng sketch khi đổi template, từ 1,652 xuống 1,383 ở Ext-1 và từ 1,640 xuống 1,372 ở Ext-2, so với bốn tập ngẫu nhiên. Trên cặp sketch–đúng ảnh nguồn, RMS cũng giảm từ 2,923 xuống 2,722 và từ 2,984 xuống 2,774. Tuy nhiên trên cặp sketch–ảnh sai lớp, đại lượng này cũng giảm từ 3,774 xuống 3,544 và từ 3,855 xuống 3,579. Chênh mAP so với chỉ dùng một tập từ trên đúng 128 nhóm ảnh là −2,46 [−4,15, −0,73] và −5,06 [−10,99, −0,10]. Phép đo ổn định đã thành công theo định nghĩa của nó, trong khi phép xếp hạng đã mất thông tin phân biệt lớp. [Phương pháp và paper nguồn](protocol.md) · [Ext-1](menu-choice-sketchy_1.json) · [Ext-2](menu-choice-sketchy_2.json) · [Kết quả từng sketch và các tập từ](menu-choice-full-kd.zip)

## Trở ngại nằm ở cách đọc sketch hay ở cách gom ảnh?

Giữ nguyên cả phân bố 128 nhóm thị giác của sketch và phân bố nhóm của từng photo. Thay biến cố “cùng nhóm thị giác” bằng “cùng lớp” thông qua bảng phân bố lớp trong từng nhóm của nửa gallery tham chiếu. Bảng dùng nhãn là chẩn đoán. Nếu xác suất nhóm của sketch là ρ, của photo là γ, bảng tỷ lệ R và tần suất lớp π, điểm chẩn đoán là tổng theo lớp của (ρR)c (γR)c / πc. Đây là tỷ số xác suất cùng đối tượng ẩn so với hai lần rút độc lập trong mô hình. Hai đầu ra của mốc 128 nhóm được phát lại đúng trên từng sketch.

| Thông tin được cấp | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Cùng nhóm thị giác, không nhãn | 80,60 / 80,13 | 75,61 / 73,28 |
| Hai nhóm dùng danh từ công khai do ảnh bỏ phiếu | 80,75 / 80,10 | 74,38 / 72,82 |
| Cấp bảng tỷ lệ **lớp thật** của nhóm | 82,08 / 79,82 | 73,52 / 73,29 |
| Cấp bảng và lớp thật của **ảnh ứng viên** | 83,48 / 79,79 | 73,30 / 73,29 |
| Cấp bảng và lớp thật của **sketch** | 99,29 / 100,00 | 99,98 / 99,84 |

Tỷ lệ ảnh thuộc lớp đông nhất trong nhóm đạt 95,20–95,58% ở hai nửa Ext-1 và 94,41–94,53% ở Ext-2, tính trọng số theo số ảnh. Cấp bảng đúng lớp giúp +1,48 điểm mAP ở Ext-1 và giảm 2,10 ở Ext-2. Ngược lại, khi đã biết lớp của sketch, cùng chỉ mục gallery có thể xếp gần như hoàn hảo ở cả hai bộ. Các hàng biết nhãn không phải kết quả triển khai. Phép thử ủng hộ việc tìm thêm bằng chứng về **chủ thể của chính truy vấn**. [Mã](population_identity.py) · [Ext-1](population-event-sketchy_1.json) · [Ext-2](population-event-sketchy_2.json) · [Kết quả theo truy vấn](population-event-full-kd.zip)
