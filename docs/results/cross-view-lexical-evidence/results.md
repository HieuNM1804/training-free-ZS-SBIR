# Một ảnh bằng chứng cho hai tên khác nhau có giúp truy hồi theo lớp?

Cùng ViT-B/32, 601 từ, seed 42 và evaluator KD-SBIR. Ext-1 có 14.179 sketch và 17.100 ảnh. Ext-2 có 12.694 sketch và 12.552 ảnh. Chia hai nửa gallery để bảng mã chỉ chấm ảnh ở nửa khác. Giữ từng sketch độc lập.

| Bảng từ tạo trên hai phần ảnh | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Semantic | 75,34 / 77,10 | 72,67 / 71,10 |
| Hai phần, hai tên khác nhau, 16 mã | 40,76 / 36,20 | 44,22 / 39,34 |
| Cấu hình chính 32 mã | 63,55 / 62,35 | 57,74 / 54,85 |
| 64 mã | 70,64 / 70,05 | 63,49 / 60,99 |
| Bảng 601 × 601 trực tiếp | 71,93 / 72,12 | 64,72 / 62,33 |
| 32 mã, cho phép hai tên trùng nhau | 75,29 / 73,49 | 67,69 / 66,99 |
| 32 mã, hai lần đọc cùng một phần ảnh | 61,23 / 59,53 | 59,01 / 55,09 |
| 32 mã, tráo ảnh giữa hai lần đọc | 5,02 / 1,21 | 3,76 / 1,88 |

Bảng mã nhận ra hai lần đọc đến từ cùng một vật thể. Log-likelihood gain trên các nửa gallery giữ lại lần lượt là 0,759–0,768 và 0,936–0,939 nat. Cùng bảng đó làm giảm 11,79 [−18,83, −4,73] và 14,93 [−24,97, −6,22] điểm mAP so với Semantic khi ghi chênh lệch theo chiều phương pháp trừ baseline. Cho phép cùng từ và sử dụng nhiều mã đều giúp. Cả hai kết quả cho thấy phương pháp đã bỏ đi bằng chứng hữu ích. [Giao thức và paper nguồn](protocol.md) · [Ext-1](lexical-score-sketchy_1.json) · [Ext-2](lexical-score-sketchy_2.json) · [Kết quả ghép cặp và hai bảng mã](lexical-full-kd.zip)

## Đối chứng biết lớp của ảnh tham chiếu

Thay đổi nguồn cung cấp cặp từ, giữ nguyên hai phân bố biên. Chọn ảnh thứ nhất đồng đều. Ảnh thứ hai hoặc là chính ảnh đó, hoặc là một ảnh khác trong cùng lớp được chọn đồng đều. Lấy kỳ vọng chính xác trên mọi cặp. Giữ nguyên bộ đọc bằng cả ảnh, bảng từ đầy đủ, mô hình cặp ngẫu nhiên và bộ tính tỷ số likelihood. Loại toàn bộ 2.500 và 2.100 ảnh nguồn của sketch khỏi tập tham chiếu mỗi split để tránh dùng lại vật thể đã được vẽ. Gallery được chấm vẫn đầy đủ.

| Hai lần đọc, bảng đủ 601 × 601 | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|
| Cùng ảnh, cho phép trùng từ | 77,84 / 76,96 | 73,33 / 72,39 |
| Hai ảnh biết là cùng lớp, cho phép trùng từ | 77,94 / 76,50 | 72,33 / 71,85 |
| Cùng ảnh, bắt buộc khác từ | 72,01 / 72,92 | 64,05 / 62,01 |
| Hai ảnh biết là cùng lớp, bắt buộc khác từ | 72,99 / 73,34 | 63,93 / 61,70 |
| Tráo nhãn, giữ kích thước nhóm, cho phép trùng từ | 8,13 / 6,85 | 7,83 / 5,50 |

Biết chính xác nhóm ảnh cùng lớp chỉ đổi +0,10 [−0,39, +0,60] và −1,00 [−2,99, +0,56] mAP so với dùng lại một ảnh khi cho phép trùng từ. Do đó, thay thế định danh ảnh bằng định danh lớp ở bước lập **một bảng chung cho mọi truy vấn** chưa đủ để đạt mục tiêu. Hai dòng dùng nhóm đúng có thông tin đặc quyền và chỉ dùng để giải thích. [Mã đối chứng](object_pair_control.py) · [Ext-1](object-pair-sketchy_1.json) · [Ext-2](object-pair-sketchy_2.json) · [Bảng theo từng truy vấn](object-pair-full-kd.zip)
